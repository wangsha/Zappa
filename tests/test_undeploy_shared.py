"""`undeploy` and `certify` must never touch a CloudFront distribution that other apps use."""

import unittest
from unittest import mock

import botocore.exceptions
from click import ClickException

from zappa.cli import ZappaCLI
from zappa.core import Zappa

OWN, OTHER = "own.lambda-url.ap-southeast-1.on.aws", "other.lambda-url.ap-southeast-1.on.aws"
ROLE = "arn:aws:iam::123456789012:role/app-dev-ZappaLambdaExecutionRole"


def client_error(code):
    return botocore.exceptions.ClientError({"Error": {"Code": code, "Message": code}}, "Operation")


def door(origins, aliases, id="E1"):
    return {
        "Id": id,
        "Origins": {"Quantity": len(origins), "Items": [{"DomainName": origin} for origin in origins]},
        "Aliases": {"Quantity": len(aliases), **({"Items": aliases} if aliases else {})},
    }


def paginator(*pages):
    return mock.Mock(**{"paginate.return_value": list(pages)})


def make_zappa(*doors, records=()):
    zappa = Zappa.__new__(Zappa)
    zappa.role_name = "app-dev-ZappaLambdaExecutionRole"
    zappa.lambda_client, zappa.cloudfront_client = mock.Mock(), mock.Mock()
    zappa.route53, zappa.iam_client, zappa.boto_session = mock.Mock(), mock.Mock(), mock.Mock()
    zappa.lambda_client.list_function_url_configs.return_value = {"FunctionUrlConfigs": [{"FunctionUrl": f"https://{OWN}/"}]}
    # The door is on the second page, as it would be in an account with many distributions.
    zappa.cloudfront_client.get_paginator.return_value = paginator(
        {"DistributionList": {"Quantity": 0}}, {"DistributionList": {"Items": list(doors)}}
    )
    zappa.cloudfront_client.get_distribution.side_effect = lambda Id: {
        "ETag": "tag",
        "Distribution": {
            "DomainName": "d1.cloudfront.net",
            "DistributionConfig": {**next(item for item in doors if item["Id"] == Id), "Enabled": True},
        },
    }
    zappa.cloudfront_client.update_distribution.return_value = {
        "ETag": "tag2",
        "Distribution": {"DomainName": "d1.cloudfront.net"},
        "ResponseMetadata": {"HTTPStatusCode": 200},
    }
    zappa.cloudfront_client.delete_distribution.return_value = {"ResponseMetadata": {"HTTPStatusCode": 204}}
    zappa.get_hosted_zone_id_for_domain = mock.Mock(return_value="Z1")
    zappa.route53.get_paginator.return_value = paginator({"ResourceRecordSets": list(records)})
    zappa.route53.change_resource_record_sets.return_value = {"ResponseMetadata": {"HTTPStatusCode": 200}}
    return zappa


class TestSharedDistribution(unittest.TestCase):
    def assert_untouched(self, zappa):
        zappa.cloudfront_client.update_distribution.assert_not_called()
        zappa.cloudfront_client.delete_distribution.assert_not_called()
        zappa.cloudfront_client.create_distribution.assert_not_called()
        zappa.route53.change_resource_record_sets.assert_not_called()

    def test_another_origin_is_refused(self):
        zappa = make_zappa(door([OTHER, OWN], ["app.example.com"]))
        with self.assertRaisesRegex(EnvironmentError, OTHER):
            zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        self.assert_untouched(zappa)

    def test_unknown_alias_is_refused(self):
        zappa = make_zappa(door([OWN], ["*.example.com"]))
        with self.assertRaisesRegex(EnvironmentError, r"\*\.example\.com"):
            zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        self.assert_untouched(zappa)

    def test_one_shared_of_two_keeps_both(self):
        zappa = make_zappa(door([OWN], ["app.example.com"]), door([OWN, OTHER], ["app.example.com"], "E2"))
        with self.assertRaises(EnvironmentError):
            zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        self.assert_untouched(zappa)

    def test_certify_refuses_to_overwrite(self):
        zappa = make_zappa(door([OTHER, OWN], ["*.example.com"]))
        with self.assertRaisesRegex(EnvironmentError, "Nothing was changed"):
            zappa.update_lambda_function_url_domains("arn:function:app-dev", ["app.example.com"], "cert", {})
        self.assert_untouched(zappa)

    def test_certify_may_change_its_own_domain(self):
        zappa = make_zappa(door([OWN], ["old.example.com"]))
        zappa.update_lambda_function_url_domains("arn:function:app-dev", ["new.example.com"], "cert", {})
        zappa.cloudfront_client.update_distribution.assert_called_once()

    def test_own_distribution_and_only_its_records_are_deleted(self):
        def alias(target, **extra):
            return {"Name": "app.example.com.", "Type": "A", "AliasTarget": {"DNSName": target}, **extra}

        mine = alias("d1.cloudfront.net.", SetIdentifier="primary", Failover="PRIMARY")
        records = [
            mine,
            alias("backup.example.net.", SetIdentifier="secondary", Failover="SECONDARY"),
            {"Name": "app.example.com.", "Type": "TXT", "TTL": 60, "ResourceRecords": [{"Value": '"x"'}]},
            {"Name": "web.example.com.", "Type": "A", "AliasTarget": {"DNSName": "d1.cloudfront.net."}},
        ]
        zappa = make_zappa(door([OWN], ["App.example.com"]), records=records)
        zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        zappa.cloudfront_client.delete_distribution.assert_called_once_with(Id="E1", IfMatch="tag2")
        changes = zappa.route53.change_resource_record_sets.call_args.kwargs["ChangeBatch"]["Changes"]
        self.assertEqual(changes, [{"Action": "DELETE", "ResourceRecordSet": mine}])

    def test_wildcard_cname_record_is_found(self):
        record = {
            "Name": "\\052.example.com.",
            "Type": "CNAME",
            "TTL": 300,
            "ResourceRecords": [{"Value": "d1.cloudfront.net"}],
        }
        zappa = make_zappa(records=[record])
        zappa.delete_route53_records("*.example.com", "d1.cloudfront.net")
        zappa.route53.change_resource_record_sets.assert_called_once()

    def test_dns_problems_do_not_stop_the_undeploy(self):
        record = {"Name": "app.example.com.", "Type": "A", "AliasTarget": {"DNSName": "d1.cloudfront.net."}}
        zappa = make_zappa(door([OWN], ["app.example.com"]), records=[record])
        zappa.route53.change_resource_record_sets.side_effect = client_error("InvalidChangeBatch")
        zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        zappa.get_hosted_zone_id_for_domain.return_value = None
        self.assertIsNone(zappa.delete_route53_records("app.example.com", "d1.cloudfront.net"))

    def test_no_function_or_url(self):
        zappa = make_zappa()
        zappa.lambda_client.list_function_url_configs.return_value = {"FunctionUrlConfigs": []}
        zappa.undeploy_function_url_custom_domain("app-dev", ["app.example.com"])
        zappa.lambda_client.list_function_url_configs.side_effect = client_error("ResourceNotFoundException")
        zappa.check_function_url_custom_domain("app-dev", ["app.example.com"])
        self.assert_untouched(zappa)


class TestUndeployCommand(unittest.TestCase):
    def cli(self, zappa, **settings):
        cli = ZappaCLI()
        cli.api_stage, cli.project_name, cli.lambda_name = "dev", "app", "app-dev"
        cli.zappa_settings = {"dev": settings}
        cli.zappa, cli.lambda_arn = zappa, "arn"
        cli.use_apigateway, cli.use_alb, cli.use_function_url = False, False, True
        cli.function_url_domains, cli.timeout_alarm_actions = ["app.example.com"], None
        cli.unschedule = mock.Mock()
        return cli

    def test_shared_distribution_stops_before_anything_is_deleted(self):
        zappa = make_zappa(door([OTHER, OWN], ["*.example.com"]))
        zappa.delete_lambda_function = mock.Mock()
        cli = self.cli(zappa)
        with self.assertRaises(ClickException):
            cli.undeploy(no_confirm=True)
        cli.unschedule.assert_not_called()
        zappa.delete_lambda_function.assert_not_called()
        zappa.cloudfront_client.delete_distribution.assert_not_called()

    def test_events_are_removed_first_and_the_role_last(self):
        zappa = mock.Mock(role_name="role", **{"delete_iam_role.return_value": None})
        cli = self.cli(zappa)
        zappa.attach_mock(cli.unschedule, "unschedule")
        cli.undeploy(no_confirm=True)
        calls = [call[0] for call in zappa.mock_calls]
        self.assertEqual(calls[:2], ["check_function_url_custom_domain", "unschedule"])
        self.assertEqual(calls[-1], "delete_iam_role")

    def test_roles_zappa_does_not_manage_are_kept(self):
        zappa = mock.Mock()
        self.cli(zappa, role_arn=ROLE).undeploy(no_confirm=True)
        cli = self.cli(zappa)
        cli.manage_roles = False
        cli.undeploy(no_confirm=True)
        zappa.delete_iam_role.assert_not_called()


class TestDeleteRole(unittest.TestCase):
    def zappa(self, regions, inline=("zappa-permissions",), attached=()):
        """`regions` maps each region to its functions' roles, or to an error code."""
        zappa = make_zappa()
        zappa.iam_client.get_role.return_value = {"Role": {"Arn": ROLE}}
        zappa.iam_client.list_role_policies.return_value = {"PolicyNames": list(inline)}
        zappa.iam_client.list_attached_role_policies.return_value = {"AttachedPolicies": list(attached)}
        zappa.boto_session.get_available_regions.return_value = list(regions)

        def client(service, region_name):
            found = regions[region_name]
            pages = paginator({"Functions": [{"FunctionName": "fn", "Role": role} for role in found]})
            if isinstance(found, str):
                pages.paginate.side_effect = client_error(found)
            return mock.Mock(**{"get_paginator.return_value": pages})

        zappa.boto_session.client.side_effect = client
        return zappa

    def test_unused_role_is_deleted(self):
        zappa = self.zappa({"a": ["arn:other"], "not-enabled": "UnrecognizedClientException"})
        self.assertIsNone(zappa.delete_iam_role())
        zappa.iam_client.delete_role_policy.assert_called_once()
        zappa.iam_client.delete_role.assert_called_once_with(RoleName=zappa.role_name)

    def test_role_is_kept_when_used_unknown_or_changed(self):
        cases = {
            "fn in b uses it": self.zappa({"a": [], "b": [ROLE]}),
            "AccessDeniedException": self.zappa({"a": [], "b": "AccessDeniedException"}),
            "did not add": self.zappa({"a": []}, inline=["zappa-permissions", "by-hand"]),
            "policies that Zappa": self.zappa({"a": []}, attached=[{"PolicyName": "x"}]),
        }
        for reason, zappa in cases.items():
            with self.subTest(reason):
                self.assertIn(reason, zappa.delete_iam_role())
                zappa.iam_client.delete_role_policy.assert_not_called()
                zappa.iam_client.delete_role.assert_not_called()

    def test_missing_role_is_fine(self):
        zappa = self.zappa({})
        zappa.iam_client.get_role.side_effect = client_error("NoSuchEntity")
        self.assertIsNone(zappa.delete_iam_role())


if __name__ == "__main__":
    unittest.main()

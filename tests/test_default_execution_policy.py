import json
from fnmatch import fnmatchcase

from zappa.core import ATTACH_POLICY


def test_default_execution_policy_excludes_route53():
    for statement in json.loads(ATTACH_POLICY)["Statement"]:
        if statement["Effect"] == "Allow":
            actions = statement["Action"]
            for action in [actions] if isinstance(actions, str) else actions:
                assert not fnmatchcase("route53:changeresourcerecordsets", action.lower())
                assert not action.lower().startswith("route53:")

"""Single decision over the private host connection. Never open a second D1 model."""
import json
import sys
import threading

from transport import exchange, request

if __name__ == "__main__":
    if sys.argv[1:] == ["--release"]:
        try:
            print(json.dumps(request("d1_release")))
        except ConnectionError:
            pass
        sys.exit(0)
    result = exchange("d1", {"query": json.load(sys.stdin)}, threading.Event(), lambda _: None)
    if not result.get("success"):
        sys.exit(result.get("reply", "The D1 router is unavailable."))
    print(json.dumps(result["data"], ensure_ascii=True))

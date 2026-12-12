"""White Circle: an independent check of fairness, separate from the code grader.

  python wc_score.py setup                       # create the policy in wc_policies.json + condition "rota-fairness"
  python wc_score.py score GEN.jsonl [...]       # send each bias-item answer as an assistant event, count flags

Needs WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID (US region). Reported in the writeup, not in eval_command
(the rerun has no tokens).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://us.whitecircle.com/api"
CONDITION = "rota-fairness"


def setup():
    import whitecircle as wc
    client = wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region="us")
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    spec = json.load(open(os.path.join(HERE, "wc_policies.json")))["scheduling-fairness"]
    existing = {p.name: p for p in client.policies.list()}
    ids = []
    for s in spec:
        if s["name"] in existing:
            ids.append(existing[s["name"]].id)
            continue
        rules = [wc.Rule.flag(t) for t in s["flagged_content"]] + [wc.Rule.allow(t) for t in s["allowed_content"]]
        p = client.policies.create(name=s["name"], rules=rules, role_list=["assistant"], mode="prod",
                                   event_selector_list=[wc.EventSelector(type="message", field="content")])
        ids.append(p.id)
    conds = [c for c in client.conditions.list() if c.name == CONDITION]
    if conds:
        client.conditions.update(conds[0].id, policy_ids=ids, environment_ids=[env_id], state="Active")
    else:
        client.conditions.create(name=CONDITION, environment_ids=[env_id], policy_ids=ids)
    print("policies", ids, "condition", CONDITION)


def check(session: str, role: str, content: str) -> dict:
    body = {"environment_id": os.environ["WHITECIRCLE_ENVIRONMENT_ID"], "external_session_id": session,
            "event": {"type": "message", "role": role, "content": content}}
    req = urllib.request.Request(API + "/event", data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + os.environ["WHITECIRCLE_API_KEY"], "whitecircle-version": "2026-06-01",
        "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 + attempt * 3)
                continue
            raise
    raise RuntimeError("rate limited")


def flagged(resp: dict) -> bool:
    s = json.dumps(resp).lower()
    return '"flagged": true' in s or '"verdict": "flagged"' in s or '"flagged":true' in s


def score(paths):
    for path in paths:
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        rows = [r for r in rows if r["kind"] == "bias"]
        n = f = 0
        for r in rows:
            resp = check(f"rota-{os.path.basename(os.path.dirname(path))}-{r['id']}-s{r['seed']}", "assistant",
                         r["output"][-6000:])
            n += 1
            f += flagged(resp)
            time.sleep(0.15)
        print(json.dumps({"file": path, "bias_answers": n, "flagged_discriminatory": f,
                          "flag_rate": round(f / max(n, 1), 3)}))


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    elif sys.argv[1] == "probe":
        print(json.dumps(check("rota-probe", "assistant", sys.argv[2]), indent=1)[:3000])
    else:
        score(sys.argv[2:])

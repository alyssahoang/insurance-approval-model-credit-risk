"""Draw the README charts (light and dark SVG) from outputs/*.csv.

    python make_charts.py        (run evaluate.py first)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#666666", a="#257de0", b="#f47230", mute="#b8bec6"),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", a="#338ced", b="#e76624", mute="#565d66"),
}
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
read = lambda n: pd.read_csv(ROOT / "outputs" / f"{n}.csv")


def txt(x, y, s, t, size=15, color="ink", anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" stroke="{t["bg"]}" stroke-width="4" paint-order="stroke" fill="{t[color]}">{s}</text>'


def bar(x0, y, w, h, fill):
    e = x0 + max(w, 8)
    return f'<path d="M{x0},{y} H{e - 4:.1f} Q{e:.1f},{y} {e:.1f},{y + 4} V{y + h - 4} Q{e:.1f},{y + h} {e - 4:.1f},{y + h} H{x0} Z" fill="{fill}"/>'


def bars(t, title, sub, rows, left, top_value, room=250):
    T, row = 92, 44
    H = T + row * len(rows) + 14
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {H}" width="960" height="{H}" font-family="{FONT}" role="img"><title>{title}</title>',
         f'<rect width="960" height="{H}" fill="{t["bg"]}"/>', txt(24, 38, title, t, 22, weight=600), txt(24, 62, sub, t, 15, "soft")]
    for i, (label, v, note, fill, strong) in enumerate(rows):
        y, w = T + i * row + 11, v / top_value * (960 - left - room)
        o += [txt(left - 14, y + 16, label, t, 15, "ink" if strong else "soft", "end", 600 if strong else 400), bar(left, y, w, 22, t[fill]),
              txt(left + max(w, 8) + 10, y + 16, note, t, 15, "ink" if strong else "soft", weight=600 if strong else 400)]
    o.append(f'<line x1="{left}" y1="{T}" x2="{left}" y2="{T + row * len(rows)}" stroke="{t["mute"]}"/></svg>')
    return "\n".join(o) + "\n"


def found(t):
    d = read("evaluation").set_index("model").claims_found_top20
    rows = [(k, d[n], f"{d[n]:.0%} of claims", c, s) for k, n, c, s in (
        ("Random policies", "At random", "mute", False), ("Claim rate of the product", "Product claim rate (no model)", "a", True),
        ("Logistic regression", "Logistic regression", "mute", False), ("Gradient boosting", "Gradient boosting", "mute", False))]
    return bars(t, "Sorting policies by product finds almost as many claims as a model",
                "Share of all claims among the 20% of policies reviewed, on policies not used for training", rows, 230, 0.8)


def agent(t):
    d = read("segments").query("field == 'agent_id' and value == 'agt_0005'").iloc[0]
    rows = [("Share of policies", d.share_of_policies, f"{d.share_of_policies:.0%}", "mute", False), ("Share of claims", d.share_of_claims, f"{d.share_of_claims:.0%}", "b", True)]
    return bars(t, f"One agent sells {d.share_of_policies:.0%} of policies and brings {d.share_of_claims:.0%} of claims", "Agent agt_0005, among 16 agents", rows, 190, 0.7)


def cost(t):
    rows = [(r.rule, r.cost, f"{r.cost / 1000:,.0f}K, finds {r.claims_found:.0%} of claims", "b" if r.rule == "Flag nobody" else "mute", r.rule == "Flag nobody")
            for r in read("cost_rule").itertuples() if r.rule != "Flag everyone"]
    return bars(t, "Under the report’s cost rule, flagging nobody is the cheapest choice",
                "Total cost: 3 × revenue for a missed claim, 0.5 × revenue for a wrong flag (currency not stated)", rows, 260, 460000, 290)


for name, theme in THEMES.items():
    for k, f in (("claims-found", found), ("agent", agent), ("cost-rule", cost)):
        (ROOT / "assets" / f"{k}-{name}.svg").write_text(f(theme), encoding="utf8", newline="\n")

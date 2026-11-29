"""NEI 그림의 정본 encoding 규칙 — make_fig4_degree.py 를 그대로 옮긴 것.

    category   -> colour 와 marker 모양
    empirical  -> 채움, 테두리 없음
    degree null-> 반투명 채움 + 테두리
    ER null    -> 테두리만, 채움 없음

같은 network 의 세 값은 같은 모양 · 같은 색이고 그리는 방식만 다르다.
colour 가 구분을 혼자 지지 않도록 모양도 함께 다르게 둔다.
"""
STYLE = {
    "Collaboration":  ("#e9c46a", "s"),
    "Social":         ("#d45087", "D"),
    "Power":          ("#6a5acd", "P"),
    "Infrastructure": ("#7fbf7b", "^"),
    "Transportation": ("#2a9d8f", "v"),
    "Brain":          ("#1f4e79", "*"),
    "Retweet":        ("#e76f51", "o"),
    "Interaction":    ("#b07aa1", "X"),
    "Biological":     ("#4c9f70", "p"),
    "Web":            ("#8c6d31", "h"),
    "Chemistry":      ("#c94f7c", "<"),
    "Ecology":        ("#3d9970", ">"),
    "Economic":       ("#7f7f7f", "d"),
    "Technological":  ("#17557a", "8"),
    "Road":           ("#e76f51", "o"),
}

ORDER = ["Social", "Brain", "Power", "Retweet", "Interaction", "Biological",
         "Collaboration", "Web", "Chemistry", "Ecology", "Transportation",
         "Economic", "Infrastructure", "Technological", "Road"]

# Road 와 Retweet 는 정본에서 같은 (colour, marker) 를 쓴다. 두 계열이 한 panel 에
# 같이 나오면 구분이 안 되므로, 그런 panel 에서는 Road 를 테두리로 한 번 더 구분한다.
CLASH = {"Road", "Retweet"}


def sty(cat):
    return STYLE.get(cat, ("#7f7f7f", "o"))


def present(cats):
    """ORDER 를 따르되 실제로 있는 category 만 (없는 걸로 panel 이 비지 않도록)."""
    s = set(cats)
    out = [c for c in ORDER if c in s]
    return out + [c for c in sorted(s) if c not in out]


def draw_real(ax, x, y, cat, s=58, alpha=0.90, zorder=4, **kw):
    """empirical — 채움, 테두리 없음."""
    c, m = sty(cat)
    return ax.scatter(x, y, marker=m, s=s, facecolors=c, edgecolors="none",
                      linewidths=0, alpha=alpha, zorder=zorder, **kw)


def draw_deg(ax, x, y, cat, s=78, alpha=0.32, zorder=3, **kw):
    """degree null — 반투명 채움 + 테두리."""
    c, m = sty(cat)
    return ax.scatter(x, y, marker=m, s=s, facecolors=c, edgecolors=c,
                      linewidths=1.2, alpha=alpha, zorder=zorder, **kw)


def draw_er(ax, x, y, cat, s=78, alpha=0.85, zorder=2, **kw):
    """ER null — 테두리만."""
    c, m = sty(cat)
    return ax.scatter(x, y, marker=m, s=s, facecolors="none", edgecolors=c,
                      linewidths=1.4, alpha=alpha, zorder=zorder, **kw)


def cat_handles(cats, ms=6.5, alpha=0.90, ring_road=False):
    """category 범례 — ORDER 순서, empirical 표기로.

    ring_road=True 면 Road 를 흰 테두리로 표시한다 (Retweet 와 색·모양이 같으므로
    그림에서 같은 처리를 했을 때 범례도 맞춘다).
    """
    from matplotlib.lines import Line2D
    h = []
    for c in present(cats):
        col, mk = sty(c)
        kw = dict(mec="white", mew=0.9) if (ring_road and c == "Road") else dict(mec="none")
        h.append(Line2D([], [], ls="", marker=mk, ms=ms, mfc=col, alpha=alpha,
                        label=c, **kw))
    return h


def ensemble_handles(ms=7):
    """세 ensemble 범례 — 모양·색은 중립 회색으로."""
    from matplotlib.lines import Line2D
    g = "#555555"
    return [Line2D([], [], ls="", marker="o", ms=ms, mfc=g, mec="none", alpha=0.90,
                   label="empirical"),
            Line2D([], [], ls="", marker="o", ms=ms + 1, mfc=g, mec=g, mew=1.2,
                   alpha=0.32, label="degree-preserving null"),
            Line2D([], [], ls="", marker="o", ms=ms + 1, mfc="none", mec=g, mew=1.4,
                   alpha=0.85, label="ER null")]

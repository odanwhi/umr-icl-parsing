"""Figures for the extended experiments (grayscale, Liberation Serif, as the paper's other figures).

Reads the score files under outputs/ and experiments/ and writes PDF and PNG files to the paper's figures directory:
  fig_kcurve   Smatch++ by number of retrieved examples (0, 1, 3, 15) on five UMR 2.0 languages
  fig_pool     Smatch++ by pool size (10%, 25%, 100%) on the 100-sentence samples
  fig_length   shared-task Smatch++ by sentence length for our parser, Orange and Sema
usage: make_figures.py [FIGDIR]
"""
import json, statistics, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "outputs"
sys.path.insert(0, str(HERE.parents[1] / "code"))
from paths import FIGURES_DIR
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES_DIR
LANGS = ["english", "arapaho", "kukama", "navajo", "sanapana"]
NAME = dict(english="English", arapaho="Arapaho", kukama="Kukama", navajo="Navajo", sanapana="Sanapana")
STYLE = dict(english=dict(color="black", ls="-", marker="o", mfc="black", lw=1.3),
             arapaho=dict(color="black", ls="--", marker="o", mfc="white", lw=0.9),
             kukama=dict(color="0.45", ls="-", marker="s", mfc="0.45", lw=0.9),
             navajo=dict(color="0.45", ls=":", marker="^", mfc="0.45", lw=1.0),
             sanapana=dict(color="0.65", ls="-.", marker="D", mfc="0.65", lw=0.9))
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 7, "pdf.fonttype": 42})


def tag(lang):
    return f"{lang}_{'paper' if lang == 'english' else 'all'}_native"


def f1(path):
    return 100 * json.loads(Path(path).read_text())["macro_f1"]


def grid(ax):
    ax.yaxis.grid(True, color="0.88", ls=":", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", name)


def kcurve():
    k0 = json.loads((OUT / "api_opus55/k0/SUMMARY.json").read_text())
    main = json.loads((OUT / "api_opus55/main/SUMMARY.json").read_text())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = {}
    for lang in LANGS:
        ys = [100 * k0[tag(lang)]["f1_mean"],
              f1(OUT / f"api_opus55/ablation_k/{tag(lang)}_k1_scores.json"),
              f1(OUT / f"api_opus55/ablation_k/{tag(lang)}_k3_scores.json"),
              100 * main[tag(lang)]["f1_mean"]]
        data[lang] = [round(y, 1) for y in ys]
        ax.plot([0, 1, 2, 3], ys, label=NAME[lang], ms=3.5, **STYLE[lang])
    ax.set_xticks([0, 1, 2, 3], ["0", "1", "3", "15"])
    ax.set_xlabel("number of retrieved examples")
    ax.set_ylabel("Smatch++ F1")
    ax.set_ylim(20, 80)
    grid(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig_kcurve")
    return data


def pool():
    summary = json.loads((HERE.parent / "ablation/ABLATION_SUMMARY.json").read_text())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = {}
    for lang in LANGS:
        pts = []
        for frac in ("0.1", "0.25"):
            row = summary.get(f"api_opus55/ablation_pool/{tag(lang)}_pool{frac}")
            if row:
                pts.append((float(frac), row["f1"]))
        if not pts:
            continue
        main_on_sample = summary[f"api_opus55/ablation_pool/{tag(lang)}_pool0.1"]["main"]
        pts.append((1.0, main_on_sample))
        data[lang] = pts
        ax.plot([100 * x for x, _ in pts], [y for _, y in pts], label=NAME[lang], ms=3.5, **STYLE[lang])
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 100], ["10%", "25%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("share of the example pool")
    ax.set_ylabel("Smatch++ F1")
    grid(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig_pool")
    return data


def length():
    stats = json.loads((HERE / "SHARED_STATS.json").read_text())
    rows = [json.loads(l) for l in (HERE / "per_sentence_shared.jsonl").read_text().splitlines()]
    buckets = [(1, 10, "1–10"), (11, 20, "11–20"), (21, 30, "21–30"), (31, 10_000, ">30")]
    systems = [("opus", "Claude Opus 5.5", dict(color="black", ls="-", marker="o", mfc="black", lw=1.3)),
               ("orange", "Orange", dict(color="0.4", ls="--", marker="s", mfc="0.4", lw=0.9)),
               ("sema", "Sema", dict(color="0.65", ls=":", marker="^", mfc="0.65", lw=1.0))]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = {}
    for key, label, st in systems:
        ys, ns = [], []
        for lo, hi, _ in buckets:
            v = [r["f1"] for r in rows if r["system"] == key and lo <= r["tokens"] <= hi]
            ys.append(100 * statistics.fmean(v)); ns.append(len(v))
        data[key] = [(round(y, 1), n) for y, n in zip(ys, ns)]
        ax.plot(range(len(buckets)), ys, label=label, ms=3.5, **st)
    ax.set_xticks(range(len(buckets)), [f"{b[2]}\n(n={n})" for b, n in zip(buckets, data["opus"] and [n for _, n in data["opus"]])])
    ax.set_xlabel("sentence length (tokens)")
    ax.set_ylabel("Smatch++ F1")
    grid(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig_length")
    return data


def official(name, code):
    path = OUT / "official" / name / "RESULT.json"
    return 100 * json.loads(path.read_text())["full"][code]["f1"] if path.exists() else None


def shared():
    stats = json.loads((HERE / "SHARED_STATS.json").read_text())
    teams = json.loads((OUT / "official/TEAMS_ALL7.json").read_text())
    codes = ["arp", "nv", "zh", "en", "cs", "la", "it"]
    names = ["Arapaho", "Navajo", "Chinese", "English", "Czech", "Latin", "Italian"]
    old = {"arp", "nv", "zh", "en"}

    def main_metric(system, code):
        if system in ("orange", "sema"):
            return 100 * teams[system]["full"][code]["f1"]
        if system == "opus":
            return official("opus55" if code in old else "opus55_new3", code)
        if system == "haiku":
            return official("haiku55_all7", code)
        runs = [official(f"{system}_r{r}" if code in old else f"{system}_r{r}_new3", code) for r in (1, 2, 3)]
        return statistics.fmean(runs)

    systems = [("orange", "Orange (fine-tuned)", dict(color="0.15", hatch="")),
               ("sema", "Sema (fine-tuned)", dict(color="0.55", hatch="")),
               ("opus", "Claude Opus 5.5", dict(color="white", hatch="")),
               ("haiku", "Claude Haiku 5.5", dict(color="0.85", hatch="")),
               ("deepseek", "DeepSeek-V4.1-Flash", dict(color="white", hatch="////")),
               ("qwen", "Qwen3-235B", dict(color="white", hatch="...."))]
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.6), sharex=True)
    width = 0.13
    data = {}
    for ax, metric, ylabel, title in ((axes[0], "smatch", "Smatch++ F1", "(a) sentence graphs"),
                                      (axes[1], "main", "juːmæʧ F1 (Full)", "(b) official main metric")):
        for j, (key, label, st) in enumerate(systems):
            ys = [stats[c]["mean"][key] if metric == "smatch" else main_metric(key, c) for c in codes]
            data.setdefault(metric, {})[key] = [round(y, 1) for y in ys]
            xs = [i + (j - 2.5) * width for i in range(len(codes))]
            ax.bar(xs, ys, width, label=label, facecolor=st["color"], edgecolor="black", linewidth=0.5, hatch=st["hatch"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 70)
        ax.set_title(title, fontsize=8, pad=3)
        grid(ax)
    axes[1].set_xticks(range(len(codes)), names)
    axes[0].legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.12), fontsize=7)
    plt.rcParams["hatch.linewidth"] = 0.5
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_shared")
    return data


if __name__ == "__main__":
    out = {}
    for name, fn in (("kcurve", kcurve), ("pool", pool), ("length", length), ("shared", shared)):
        try:
            out[name] = fn()
        except (FileNotFoundError, KeyError) as exc:
            print("skipped", name, exc)
    (HERE / "FIGURE_DATA.json").write_text(json.dumps(out, indent=1))

"""
DAG Structure Learning & Visualization:
1. Learn an unconstrained data-driven DAG on UCMF_bn_train.csv via Hill Climbing + BIC.
2. Learn a domain-constrained DAG blocking implausible reverse edges (e.g., exam findings
   or diagnosis causing patient age/sex/referral reason).
3. Compare network complexity, BIC/BDeu scores, and the Markov Blanket of normal_x_anormal.
4. Save learned edges (results/modeling/bn_structure_edges.csv) and side-by-side DAG visualization
   (figures/modeling/bayesian_network_dag.png).
"""
import inspect
import os
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pgmpy.causal_discovery import HillClimbSearch
from pgmpy.structure_score import BIC, BDeu

try:
    from pgmpy.estimators import ExpertKnowledge
except ImportError:
    from pgmpy.causal_discovery import ExpertKnowledge

try:
    from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
except ImportError:
    from pgmpy.models import BayesianNetwork

from prepare_split import ROOT, TARGET
from bn_prepare import BN_NODES, load_bn_splits

DEMOGRAPHICS = ["sexo", "age_group", "convenio_grupo"]
REFERRAL = ["motivo_1", "motivo2_grupo", "sintomas"]
CLINICAL = ["sopro", "b2", "pulsos", "bp_cat", "bmi_cat", "fc_adj_cat"]


def build_domain_blacklist():
    """Enforce plausible clinical directionality without forcing specific edges."""
    black_list = []

    # 1. Nothing can cause root demographics (sexo, age_group, convenio_grupo)
    for demo in DEMOGRAPHICS:
        for node in BN_NODES:
            if node != demo:
                black_list.append((node, demo))

    # 2. Diagnosis (target) cannot cause referral reasons or symptoms
    for ref in REFERRAL:
        black_list.append((TARGET, ref))

    # 3. Secondary grouped referral reason cannot cause primary referral reason
    black_list.append(("motivo2_grupo", "motivo_1"))

    # 4. Physical exam / vitals cannot cause referral reasons
    for clin in CLINICAL:
        for ref in REFERRAL:
            black_list.append((clin, ref))

    return list(set(black_list))


def learn_dag(train_df, black_list=None, max_indegree=4):
    """Run Hill Climbing search optimizing BIC score and convert PDAG -> DAG if needed."""
    bic = BIC(train_df)
    ek = ExpertKnowledge(forbidden_edges=black_list) if black_list else None

    init_sig = inspect.signature(HillClimbSearch.__init__).parameters
    if "data" in init_sig:
        hc = HillClimbSearch(train_df)
        est_sig = inspect.signature(hc.estimate).parameters
        kwargs = {"scoring_method": bic, "max_indegree": max_indegree, "show_progress": False}
        if black_list:
            if "expert_knowledge" in est_sig:
                kwargs["expert_knowledge"] = ek
            elif "black_list" in est_sig:
                kwargs["black_list"] = black_list
        dag = hc.estimate(**kwargs)
    else:
        init_kwargs = {}
        if "scoring_method" in init_sig:
            init_kwargs["scoring_method"] = bic
        if "max_indegree" in init_sig:
            init_kwargs["max_indegree"] = max_indegree
        if "show_progress" in init_sig:
            init_kwargs["show_progress"] = False
        if ek is not None and "expert_knowledge" in init_sig:
            init_kwargs["expert_knowledge"] = ek

        hc = HillClimbSearch(**init_kwargs)
        fit_sig = inspect.signature(hc.fit).parameters
        fit_kwargs = {}
        if "scoring_method" in fit_sig and "scoring_method" not in init_kwargs:
            fit_kwargs["scoring_method"] = bic
        if "max_indegree" in fit_sig and "max_indegree" not in init_kwargs:
            fit_kwargs["max_indegree"] = max_indegree
        if "show_progress" in fit_sig and "show_progress" not in init_kwargs:
            fit_kwargs["show_progress"] = False
        if ek is not None and "expert_knowledge" in fit_sig and "expert_knowledge" not in init_kwargs:
            fit_kwargs["expert_knowledge"] = ek

        hc.fit(train_df, **fit_kwargs)
        dag = getattr(hc, "causal_graph_", None) or getattr(hc, "model_", None)

    if hasattr(dag, "to_dag"):
        dag = dag.to_dag()

    model = BayesianNetwork()
    model.add_nodes_from(BN_NODES)
    for u, v in dag.edges():
        if not model.has_edge(v, u) and not nx.has_path(model, v, u):
            model.add_edge(u, v)
    # enforce the blacklist: the search (or the PDAG -> DAG conversion) may orient
    # an edge in a forbidden direction; reverse it if allowed, otherwise drop it
    if black_list:
        forbidden = set(black_list)
        for u, v in list(model.edges()):
            if (u, v) in forbidden:
                model.remove_edge(u, v)
                if (v, u) not in forbidden and not nx.has_path(model, u, v):
                    model.add_edge(v, u)
        bad = [e for e in model.edges() if e in forbidden]
        assert not bad, f"forbidden edges remain: {bad}"
    bic_val = bic.score(model)
    bdeu_val = BDeu(train_df, equivalent_sample_size=10).score(model)
    return model, round(bic_val, 2), round(bdeu_val, 2)


def plot_dags(unconstrained_model, constrained_model, out_path):
    """Side-by-side layered DAG plot highlighting the target and its Markov Blanket."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))

    pos = {
        "sexo": (-1.3, 3.0),
        "age_group": (0.0, 3.0),
        "convenio_grupo": (1.3, 3.0),
        "motivo_1": (-1.3, 2.0),
        "motivo2_grupo": (0.0, 2.0),
        "sintomas": (1.3, 2.0),
        "sopro": (-1.5, 1.0),
        "b2": (-0.9, 1.0),
        "pulsos": (-0.3, 1.0),
        "bp_cat": (0.3, 1.0),
        "bmi_cat": (0.9, 1.0),
        "fc_adj_cat": (1.5, 1.0),
        TARGET: (0.0, 0.0),
    }

    configs = [
        (axes[0], unconstrained_model, "A. Unconstrained DAG (Hill Climbing + BIC)"),
        (axes[1], constrained_model, "B. Domain-Constrained DAG (Clinical Directionality)"),
    ]

    for ax, model, title in configs:
        g = nx.DiGraph()
        g.add_nodes_from(BN_NODES)
        g.add_edges_from(model.edges())

        mb = set(model.get_markov_blanket(TARGET))
        node_colors = []
        for n in g.nodes():
            if n == TARGET:
                node_colors.append("#d95f02")       # Target (orange)
            elif n in mb:
                node_colors.append("#2b5c8f")       # Markov Blanket (deep blue)
            else:
                node_colors.append("#8da0cb")       # Outside Markov Blanket (muted slate)

        nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=1950, alpha=0.95, ax=ax)
        nx.draw_networkx_labels(g, pos, font_size=7, font_color="white", font_weight="bold", ax=ax)
        nx.draw_networkx_edges(
            g,
            pos,
            edge_color="#444444",
            arrows=True,
            arrowstyle="-|>",
            arrowsize=14,
            width=1.4,
            connectionstyle="arc3,rad=0.08",
            node_size=1950,
            ax=ax,
        )
        ax.set_title(f"{title}\n({len(g.edges())} edges | Markov Blanket size = {len(mb)})",
                     fontsize=11, fontweight="bold", loc="left")
        ax.set_xlim(-1.85, 1.85)
        ax.set_ylim(-0.45, 3.45)
        ax.axis("off")

    legend_handles = [
        mpatches.Patch(color="#d95f02", label="Target (normal_x_anormal)"),
        mpatches.Patch(color="#2b5c8f", label="In Target's Markov Blanket"),
        mpatches.Patch(color="#8da0cb", label="Conditionally Independent Given MB"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    train_bn, _ = load_bn_splits(keep_nan=False)

    print("Learning unconstrained DAG (Hill Climbing + BIC)...")
    unc_model, unc_bic, unc_bdeu = learn_dag(train_bn, black_list=None, max_indegree=4)

    print("Learning domain-constrained DAG (Hill Climbing + BIC + clinical blacklist)...")
    con_model, con_bic, con_bdeu = learn_dag(train_bn, black_list=build_domain_blacklist(), max_indegree=4)

    for label, mod, bic_v, bdeu_v in [
        ("UNCONSTRAINED DAG", unc_model, unc_bic, unc_bdeu),
        ("DOMAIN-CONSTRAINED DAG", con_model, con_bic, con_bdeu),
    ]:
        mb = sorted(mod.get_markov_blanket(TARGET))
        parents = sorted(mod.get_parents(TARGET))
        children = sorted(mod.get_children(TARGET))
        print(f"\n{'=' * 75}")
        print(f"{label}: {len(mod.edges())} edges | BIC = {bic_v} | BDeu = {bdeu_v}")
        print(f"{'=' * 75}")
        print(f"  Target parents       : {parents}")
        print(f"  Target children      : {children}")
        print(f"  Target Markov Blanket: {mb}")
        print("  All learned edges:")
        for u, v in sorted(mod.edges()):
            print(f"    {u} -> {v}")

    edge_rows = []
    for dag_type, mod in [("unconstrained", unc_model), ("constrained", con_model)]:
        for u, v in sorted(mod.edges()):
            edge_rows.append({"dag_type": dag_type, "source": u, "target": v})
    edges_df = pd.DataFrame(edge_rows)

    os.makedirs(os.path.join(ROOT, "results", "modeling"), exist_ok=True)
    out_csv = os.path.join(ROOT, "results", "modeling", "bn_structure_edges.csv")
    edges_df.to_csv(out_csv, index=False)

    out_png = os.path.join(ROOT, "figures", "modeling", "bayesian_network_dag.png")
    plot_dags(unc_model, con_model, out_png)
    print(f"\nSaved:\n  {out_csv}\n  {out_png}")


if __name__ == "__main__":
    main()
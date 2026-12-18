"""Cohort flow for the G5 supplement, from the same counts as Table S2."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def flow_diagram(flow):
    sites = ['MGB', 'UTSW', 'Stanford', 'ECUH']
    orders, positive, tested, eligible = [], [], [], []
    reasons = ['N_no_recorded_prior_R', 'N_excl_0_14d_or_not_vis', 'N_gt_730d_prior_R']
    assert len(flow) == 16 and flow.antibiotic.nunique() == 4
    assert (flow.N_positive_with_target_AST ==
            flow[reasons].sum(axis=1) + flow.N_eval_15_730d).all()
    for site in sites:
        d = flow[flow.health_system.str.startswith(site)]
        assert len(d) == d.antibiotic.nunique() == 4
        assert d.N_source_orders.nunique() == d.N_positive_orders.nunique() == 1
        # Order totals repeat across drugs. Only order–drug pairs are additive.
        orders.append(d.N_source_orders.iloc[0])
        positive.append(d.N_positive_orders.iloc[0])
        tested.append(d.N_positive_with_target_AST.sum())
        eligible.append(d.N_eval_15_730d.sum())

    fig = plt.figure(figsize=(9.8, 6.12))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 9.8), ylim=(6.12, 0))
    ax.axis('off')

    def label(x, y, text, size=10, bold=False, align='center'):
        ax.text(x, y, text, ha=align, va='center', color='black', fontsize=size,
                weight='bold' if bold else 'normal')

    def box(x, y, width, height):
        ax.add_patch(Rectangle((x, y), width, height, fc='white', ec='black', lw=.85))

    def arrow(x, y, x2, y2):
        ax.annotate('', (x2, y2), (x, y), arrowprops=dict(
            arrowstyle='-|>', color='black', lw=.85, shrinkA=0, shrinkB=0,
            mutation_scale=11))

    def stage(y, title, counts):
        box(.02, y, 5.22, .78)
        label(2.63, y+.18, f'{title} (n = {sum(counts):,})', 11, True)
        for x, site, count in zip([.70, 1.97, 3.29, 4.56], sites, counts):
            label(x, y+.43, site, 9.5)
            label(x, y+.63, f'{count:,}')

    stage(.02, 'Source culture orders', orders)
    arrow(2.63, .80, 2.63, 1.34)
    arrow(2.63, 1.07, 5.79, 1.07)
    box(5.79, .75, 3.99, .64)
    label(7.785, .95, 'Excluded culture orders', 10.5, True)
    label(7.785, 1.20, f'No recorded positive result (n = {sum(orders)-sum(positive):,})')

    stage(1.34, 'Positive culture orders', positive)
    arrow(2.63, 2.12, 2.63, 2.83)
    label(2.89, 2.47, 'Each order contributed one pair per study drug\nwith a measured susceptibility result.', 10, align='left')
    stage(2.83, 'Tested order–drug pairs', tested)
    arrow(2.63, 3.61, 2.63, 4.49)
    arrow(2.63, 4.05, 5.79, 4.05)
    box(5.79, 3.42, 3.99, 1.26)
    label(7.785, 3.63, f'Excluded pairs (n = {sum(tested)-sum(eligible):,})', 10.5, True)
    for j, (reason, count) in enumerate(zip([
            'No recorded same-drug resistance',
            'Records only 0–14 days earlier or unavailable',
            'Resistance only >730 days earlier'], flow[reasons].sum())):
        label(5.92, 3.93+j*.26, reason, 9.4, align='left')
        label(9.65, 3.93+j*.26, f'{count:,}', 9.4, align='right')

    box(.02, 4.49, 5.22, .60)
    label(2.63, 4.66, f'Eligible order–drug pairs (n = {sum(eligible):,})', 11, True)
    label(2.63, 4.92, 'Recorded resistance to the same drug 15–730 days earlier')
    ax.plot([2.63, 2.63], [5.09, 5.30], lw=.85, color='black')
    ax.plot([1.975, 7.00], [5.30, 5.30], lw=.85, color='black')
    for x in (1.975, 7.00):
        arrow(x, 5.30, x, 5.51)
    box(.02, 5.51, 3.91, .59)
    label(1.975, 5.68, 'Model development', 11, True)
    label(1.975, 5.93, f'MGB (n = {eligible[0]:,})')
    box(4.22, 5.51, 5.56, .59)
    label(7.00, 5.68, f'External validation (n = {sum(eligible[1:]):,})', 11, True)
    label(7.00, 5.93, '     '.join(f'{s} {n:,}' for s, n in zip(sites[1:], eligible[1:])))
    return fig

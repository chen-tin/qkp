"""Versioned FPGA grade: pass quality on each seed before rewarding area."""
MARGIN = 0.01


def area(build):
    use = build['utilization']
    logic, ram = use['ICESTORM_LC'], use['ICESTORM_RAM']
    return logic['used'] / logic['available'] + ram['used'] / ram['available']


def grade(report, candidate, baseline):
    candidate_area, reference_area = area(candidate), area(baseline)
    qualified = report['kind'] == 'scored' and all(
        delta >= -MARGIN for delta in report['per_seed_difference'].values())
    return dict(report, grading_version='fpga-quality-area-v1',
                candidate_fidelity=report['reward'] if report['kind'] == 'scored' else None,
                quality_margin=MARGIN, quality_passed=qualified,
                candidate_area=candidate_area, reference_area=reference_area,
                reference_hardware=baseline,
                reward=reference_area / (candidate_area + reference_area) if qualified else 0.)

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from topfarm.parallel_runner import ParallelRunner


# Top-level function required for pickle compatibility (Windows multiprocessing uses spawn)
def _simple_seq_runner(state_lst):
    """Return (cost, state, recorder) for each numeric state value."""
    return [(float(s), {'val': float(s)}, []) for s in state_lst]


@pytest.fixture
def pool_cleanup():
    """Collect pools and terminate them after each test."""
    pools = []
    yield pools
    for pool in pools:
        pool.terminate()
        pool.join()


def test_returns_best_with_minimum_cost(pool_cleanup):
    runner = ParallelRunner(processes=2)
    pool_cleanup.append(runner.pool)
    state_lst = [3.0, 1.0, 4.0, 2.0]
    best, _ = runner(state_lst, _simple_seq_runner)
    assert best[0] == pytest.approx(1.0)


def test_returns_all_results(pool_cleanup):
    runner = ParallelRunner(processes=2)
    pool_cleanup.append(runner.pool)
    state_lst = [3.0, 1.0, 4.0, 2.0]
    _, results = runner(state_lst, _simple_seq_runner)
    assert len(results) == len(state_lst)


def test_best_matches_argmin_over_all_results(pool_cleanup):
    runner = ParallelRunner(processes=2)
    pool_cleanup.append(runner.pool)
    state_lst = [5.0, 2.0, 8.0, 1.0, 3.0, 7.0]
    best, results = runner(state_lst, _simple_seq_runner)
    costs = [r[0] for r in results]
    assert best[0] == pytest.approx(min(costs))


def test_single_process(pool_cleanup):
    runner = ParallelRunner(processes=1)
    pool_cleanup.append(runner.pool)
    state_lst = [2.0, 0.5, 1.0]
    best, results = runner(state_lst, _simple_seq_runner)
    assert best[0] == pytest.approx(0.5)
    assert len(results) == len(state_lst)


def test_result_tuple_structure(pool_cleanup):
    runner = ParallelRunner(processes=2)
    pool_cleanup.append(runner.pool)
    state_lst = [1.0, 2.0]
    best, results = runner(state_lst, _simple_seq_runner)
    cost, state, recorder = best
    assert isinstance(cost, float)
    assert isinstance(state, dict)
    assert isinstance(recorder, list)


def test_results_contain_all_states(pool_cleanup):
    runner = ParallelRunner(processes=2)
    pool_cleanup.append(runner.pool)
    state_lst = [10.0, 20.0, 30.0, 40.0]
    _, results = runner(state_lst, _simple_seq_runner)
    returned_costs = sorted(r[0] for r in results)
    assert returned_costs == pytest.approx(sorted(state_lst))


def test_module_level_seq_runner_is_importable(pool_cleanup):
    runner = ParallelRunner(processes=1)
    pool_cleanup.append(runner.pool)
    runner._start_method = 'forkserver'
    runner._check_importable(_simple_seq_runner)


def test_interactive_seq_runner_raises(pool_cleanup, monkeypatch):
    # A function from an interactive __main__ cannot be imported by spawn/forkserver workers, so the
    # runner must raise before submitting tasks instead of waiting forever for the lost results
    runner = ParallelRunner(processes=1)
    pool_cleanup.append(runner.pool)
    runner._start_method = 'forkserver'
    monkeypatch.delattr(sys.modules['__main__'], '__file__', raising=False)

    def interactive(state_lst):
        return []
    interactive.__module__ = '__main__'
    with pytest.raises(ValueError, match="interactive session"):
        runner([1.0], interactive)


def test_interactive_seq_runner_allowed_with_fork(pool_cleanup, monkeypatch):
    runner = ParallelRunner(processes=1)
    pool_cleanup.append(runner.pool)
    runner._start_method = 'fork'
    monkeypatch.delattr(sys.modules['__main__'], '__file__', raising=False)

    def interactive(state_lst):
        return []
    interactive.__module__ = '__main__'
    runner._check_importable(interactive)


def test_interactive_session_does_not_hang():
    # End to end: a function defined in "python -c" with the spawn start method used to hang in
    # pool.map; it must now fail promptly with the explanatory error
    code = textwrap.dedent("""
        import multiprocessing
        multiprocessing.set_start_method('spawn')
        from topfarm.parallel_runner import ParallelRunner
        def seq(lst):
            return [(float(s), {}, []) for s in lst]
        runner = ParallelRunner(1)
        try:
            runner([1.0], seq)
        finally:
            runner.pool.terminate()
    """)
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "interactive session" in proc.stderr

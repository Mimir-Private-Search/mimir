"""
Empty on purpose: its only job is to mark this directory as pytest's
rootdir, so repo-root modules (utils.py) and packages (cost_analysis,
noise_analysis, param_search) import the same way here as they do from
the scripts that actually use them (`python -m param_search.foo` run from
this directory).
"""

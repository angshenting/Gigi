#!/usr/bin/env python3
"""Windows BBA smoke-test — verifies pythonnet, EPBot, DDS, BEN models,
BBABotBid and BotBid all load and run on this machine.

Run on native Windows after creating a Python 3.10 environment with the
required dependencies. Exits 0 if every smoke test passes.

Usage:
    python -m rlbridge.scripts.scout_bba
    python -m rlbridge.scripts.scout_bba --conf BEN-21GF-ACE.conf

Optional ``--conf`` selects which BEN config to load (default
``BEN-21GF-ACE.conf``); the other useful one is ``BBA-21GF.conf`` (BBA
fully controls bidding).
"""

import argparse
import os
import platform
import sys
import traceback

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC_DIR = os.path.join(REPO_ROOT, 'src')
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SRC_DIR)


_EXIT = 0


def _say(prefix, msg):
    print(f"{prefix:5s} {msg}", flush=True)


def info(msg): _say("INFO", msg)
def ok(msg):   _say("OK",   msg)


def fail(msg, exc=None):
    global _EXIT
    _EXIT = 1
    _say("FAIL", msg)
    if exc is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__)


def step_clr():
    try:
        import clr  # noqa: F401
        ok("pythonnet (clr) imported")
        return True
    except Exception as e:
        fail("pythonnet not installed (`pip install pythonnet`)", e)
        return False


def step_epbot():
    try:
        from bba.BBA import BBABotBid
        version = BBABotBid(None, None, None, None, None, None, None, False).version()
        ok(f"EPBot DLL loaded; version={version}")
        return True
    except Exception as e:
        fail("BBABotBid load failed (Windows + bin/EPBot64.dll required)", e)
        return False


def step_bbabot_one_bid():
    """Construct a real BBABotBid and ask for one bid — proves the pipeline
    works end-to-end inside BBA."""
    try:
        from bba.BBA import BBABotBid
        cc = os.path.join(REPO_ROOT, 'BBA', 'CC', 'GIB-BBO.bbsa')
        if not os.path.exists(cc):
            fail(f"BBA convention card not found: {cc}")
            return False
        # South (position=2), dealer N (0), arbitrary 13-card hand.
        bot = BBABotBid(cc, cc, 2,
                        'AT762.K74.Q8.654',
                        [True, True], 0, False, False)
        bid = bot.bid(['PASS', '1H'])
        ok(f"BBABotBid produced bid={bid!r} for ['PASS','1H']")
        return True
    except Exception as e:
        fail("BBABotBid.bid() failed end-to-end", e)
        return False


def step_dds():
    try:
        from rlbridge.engine.dds import get_solver
        solver = get_solver()
        ok(f"DDS solver instantiated: {type(solver).__name__} (mode=1)")
        return True
    except Exception as e:
        fail("DDS solver load failed (bin/dds.dll required on Windows)", e)
        return False


def step_ben_models(conf_name):
    conf_path = os.path.join(SRC_DIR, 'config', conf_name)
    if not os.path.exists(conf_path):
        fail(f"BEN config not found: {conf_path}")
        return None, None
    try:
        from configparser import ConfigParser
        from nn.models_tf2 import Models
        from sample import Sample
        conf = ConfigParser()
        conf.read(conf_path)
        models = Models.from_conf(conf, base_path=REPO_ROOT, verbose=False)
        sample_helper = Sample.from_conf(conf, verbose=False)
        ok(f"BEN models + Sample loaded from {conf_name}")
        for attr in ('use_bba', 'use_bba_rollout', 'use_bba_to_count_aces',
                     'pimc_use_declaring', 'pimc_use_defending',
                     'no_search_threshold', 'bidder_model'):
            val = getattr(models, attr, '<absent>')
            shown = type(val).__name__ if hasattr(val, 'predict') else val
            info(f"  models.{attr} = {shown}")
        return models, sample_helper
    except Exception as e:
        fail(f"BEN models / Sample load failed for {conf_name}", e)
        return None, None


def step_botbid_real_sample(models, sample_helper):
    """Construct a BotBid with a *real* Sample (not _MockSampler) and ask
    for one bid. This exercises the BBA-rollout path when the config has
    use_bba_rollout=True."""
    try:
        from botbidder import BotBid
        bot = BotBid(
            vuln=[False, False],
            hand_str='AKQJ.AKQJ.AKQ.AKQ',
            models=models,
            sampler=sample_helper,
            seat=0,
            dealer=0,
            ddsolver=None,
            bba_is_controlling=False,
            verbose=False,
        )
        resp = bot.bid([])  # opening bid
        ok(f"BotBid (real Sample) produced opening bid={resp.bid!r}")
        return True
    except Exception as e:
        fail("BotBid construction or bidding failed with real Sample", e)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conf', default='BEN-21GF-ACE.conf',
                        help='BEN config to load (default BEN-21GF-ACE.conf)')
    parser.add_argument('--skip-botbid', action='store_true',
                        help='skip the final BotBid+real-Sample test '
                             '(useful if it surfaces an unrelated bug)')
    args = parser.parse_args()

    info(f"Python {sys.version.split()[0]} on {platform.platform()}")
    info(f"sys.platform = {sys.platform}")
    info(f"arch = {platform.architecture()[0]}")
    info(f"REPO_ROOT = {REPO_ROOT}")
    print()

    if not step_clr():
        sys.exit(_EXIT)
    if not step_epbot():
        info("Subsequent BBA-dependent tests will be skipped.")
        sys.exit(_EXIT)
    step_bbabot_one_bid()
    step_dds()
    models, sample_helper = step_ben_models(args.conf)
    if models is not None and not args.skip_botbid:
        step_botbid_real_sample(models, sample_helper)

    print()
    if _EXIT == 0:
        ok("ALL SMOKE TESTS PASSED — proceed to apples-to-apples baseline replay.")
    else:
        _say("FAIL", "one or more smoke tests failed; fix before going further.")
    sys.exit(_EXIT)


if __name__ == '__main__':
    main()

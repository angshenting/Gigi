"""Main self-play training loop."""

import os
import time
import logging

import torch
import numpy as np

from rlbridge.engine.deal import Deal
from rlbridge.engine.game import Game
from rlbridge.engine.batch_game import BatchGameRunner
from rlbridge.engine.agents import RandomAgent
from rlbridge.engine.experience import GameResult
from rlbridge.model.config import ModelConfig
from rlbridge.model.network import BridgeModel
from rlbridge.model.nn_agent import NNAgent
from rlbridge.training.config import TrainingConfig, compute_temperature
from rlbridge.training.reward import compute_par, compute_pars_batch, compute_reward, assign_rewards
from rlbridge.training.ppo import PPOTrainer

logger = logging.getLogger(__name__)


class SelfPlayTrainer:
    """Self-play RL training loop for bridge."""

    def __init__(self, model_config: ModelConfig = None,
                 training_config: TrainingConfig = None,
                 ben_models=None):
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()

        self.model = BridgeModel(self.model_config)
        self.ppo = PPOTrainer(
            self.model, self.training_config, self.model_config
        )
        self.device = self.training_config.device
        self.ben_models = ben_models

        self.iteration = 0
        self.best_eval_score = float('-inf')

        self._wandb = self._init_wandb()

    def _init_wandb(self):
        """Initialise W&B if WANDB_PROJECT is set; otherwise no-op."""
        project = os.environ.get('WANDB_PROJECT')
        if not project:
            return None
        try:
            import wandb
        except ImportError:
            logger.warning("WANDB_PROJECT set but wandb not installed; skipping")
            return None
        config = {**vars(self.model_config), **vars(self.training_config)}
        wandb.init(
            project=project,
            name=os.environ.get('WANDB_RUN_NAME'),
            config=config,
            resume='allow',
        )
        return wandb

    def _wandb_log(self, payload: dict, step: int):
        if self._wandb is not None:
            self._wandb.log(payload, step=step)

    def run(self):
        """Main training loop."""
        logger.info("Starting self-play training")
        logger.info(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")

        for iteration in range(self.training_config.num_iterations):
            self.iteration = iteration
            t0 = time.time()

            # 1. Self-play
            t1 = time.time()
            results = self._self_play()
            t_play = time.time() - t1

            # 2. Compute PAR for each deal (skip when using BEN reference scores)
            t1 = time.time()
            if self.training_config.reward_mode != 'ben':
                self._compute_pars(results)
            t_par = time.time() - t1

            # 3. Process trajectories
            t1 = time.time()
            trajectories = self._process_trajectories(results)
            t_traj = time.time() - t1

            # 4. PPO update
            t1 = time.time()
            metrics = self.ppo.update(trajectories)
            t_ppo = time.time() - t1

            elapsed = time.time() - t0

            # Logging
            avg_score = np.mean([r.score_ns for r in results])
            avg_par = np.mean([r.par_ns for r in results if r.par_ns is not None] or [0])
            avg_imp = 0.0
            if any(r.par_ns is not None for r in results):
                imps = [compute_reward(r.score_ns, r.par_ns)[0]
                        for r in results if r.par_ns is not None]
                avg_imp = np.mean(imps) if imps else 0.0

            n_passed = sum(1 for r in results if r.contract is None)
            temperature = compute_temperature(self.training_config, iteration)

            logger.info(
                f"Iter {iteration:5d} | "
                f"games={len(results)} | "
                f"passed_out={n_passed} | "
                f"avg_score={avg_score:.0f} | "
                f"avg_par={avg_par:.0f} | "
                f"avg_imp={avg_imp:.1f} | "
                f"ploss={metrics.get('policy_loss', 0):.4f} | "
                f"vloss={metrics.get('value_loss', 0):.4f} | "
                f"ent={metrics.get('entropy', 0):.4f} | "
                f"temp={temperature:.3f} | "
                f"t_play={t_play:.1f}s | "
                f"t_par={t_par:.1f}s | "
                f"t_traj={t_traj:.1f}s | "
                f"t_ppo={t_ppo:.1f}s | "
                f"time={elapsed:.1f}s"
            )

            self._wandb_log({
                'train/games': len(results),
                'train/passed_out': n_passed,
                'train/avg_score': avg_score,
                'train/avg_par': avg_par,
                'train/avg_imp': avg_imp,
                'train/policy_loss': metrics.get('policy_loss', 0),
                'train/value_loss': metrics.get('value_loss', 0),
                'train/entropy': metrics.get('entropy', 0),
                'train/temperature': temperature,
                'time/play_s': t_play,
                'time/par_s': t_par,
                'time/traj_s': t_traj,
                'time/ppo_s': t_ppo,
                'time/total_s': elapsed,
            }, step=iteration)

            # 5. Evaluate periodically
            if (iteration + 1) % self.training_config.eval_interval == 0:
                self._evaluate(iteration)

            # 6. Checkpoint
            if (iteration + 1) % self.training_config.checkpoint_interval == 0:
                self._checkpoint(iteration)

    def _self_play(self) -> list:
        """Run self-play games (batched, vs BEN, or mixed pool)."""
        n_games = self.training_config.games_per_iteration
        pool_ratio = self.training_config.pool_ben_ratio

        # Mixed pool: split between batched self-play and sequential BEN games
        if self.ben_models is not None and 0 < pool_ratio < 1:
            return self._self_play_pool(n_games, pool_ratio)

        # Pure BEN opponent
        if self.ben_models is not None:
            return self._self_play_vs_ben()

        # Pure self-play (batched)
        self.model.eval()
        temperature = compute_temperature(self.training_config, self.iteration)
        deals = [Deal.random() for _ in range(n_games)]
        runner = BatchGameRunner(self.model, self.model_config,
                                 temperature, self.device)
        results = runner.play_games(deals)
        self.model.train()
        return results

    def _self_play_pool(self, n_games: int, ben_ratio: float) -> list:
        """Run mixed self-play: some batched NN-vs-NN, some sequential NN-vs-BEN."""
        from rlbridge.engine.ben_agent import BenAgent

        n_ben = int(n_games * ben_ratio)
        n_self = n_games - n_ben

        self.model.eval()
        temperature = compute_temperature(self.training_config, self.iteration)
        results = []

        # Batched self-play games
        if n_self > 0:
            deals = [Deal.random() for _ in range(n_self)]
            runner = BatchGameRunner(self.model, self.model_config,
                                     temperature, self.device)
            results.extend(runner.play_games(deals))

        # Sequential BEN games
        use_ben_reward = self.training_config.reward_mode == 'ben'
        for i in range(n_ben):
            deal = Deal.random()
            agents = [
                NNAgent(self.model, self.model_config,
                        temperature=temperature, device=self.device),  # N
                BenAgent(self.ben_models, deal),                       # E
                NNAgent(self.model, self.model_config,
                        temperature=temperature, device=self.device),  # S
                BenAgent(self.ben_models, deal),                       # W
            ]
            try:
                result = Game(agents, deal).play()
                result.opponent_type = 'ben'
            except Exception as e:
                logger.debug(f"BEN pool game {i} failed: {e}")
                continue

            if use_ben_reward:
                ref_agents = [BenAgent(self.ben_models, deal) for _ in range(4)]
                try:
                    ref_result = Game(ref_agents, deal).play()
                    result.par_ns = ref_result.score_ns
                except Exception as e:
                    logger.debug(f"BEN reference game {i} failed: {e}")
                    continue

            results.append(result)

        self.model.train()
        return results

    def _self_play_vs_ben(self) -> list:
        """Run games with NN as NS and BEN as EW (sequential).

        When reward_mode='ben', also plays a BEN-vs-BEN reference game on the
        same deal and sets result.par_ns = ref_score_ns (so downstream reward
        computation measures IMP gain vs BEN instead of vs DDS PAR).
        """
        from rlbridge.engine.ben_agent import BenAgent

        self.model.eval()
        temperature = compute_temperature(self.training_config, self.iteration)
        n_games = self.training_config.games_per_iteration
        use_ben_reward = self.training_config.reward_mode == 'ben'
        results = []

        for i in range(n_games):
            deal = Deal.random()
            agents = [
                NNAgent(self.model, self.model_config,
                        temperature=temperature, device=self.device),  # N
                BenAgent(self.ben_models, deal),                       # E
                NNAgent(self.model, self.model_config,
                        temperature=temperature, device=self.device),  # S
                BenAgent(self.ben_models, deal),                       # W
            ]
            try:
                result = Game(agents, deal).play()
                result.opponent_type = 'ben'
            except Exception as e:
                logger.debug(f"BEN game {i} failed: {e}")
                continue

            if use_ben_reward:
                # Play BEN-vs-BEN reference on same deal
                ref_agents = [BenAgent(self.ben_models, deal) for _ in range(4)]
                try:
                    ref_result = Game(ref_agents, deal).play()
                    result.par_ns = ref_result.score_ns
                except Exception as e:
                    logger.debug(f"BEN reference game {i} failed: {e}")
                    continue  # skip deal entirely if reference fails

            results.append(result)

        if len(results) < n_games:
            logger.info(f"BEN self-play: {len(results)}/{n_games} games succeeded")

        self.model.train()
        return results

    def _compute_pars(self, results: list):
        """Compute PAR scores for all deals using batch DDS."""
        t0 = time.time()
        deals = [r.deal for r in results]
        pars = compute_pars_batch(deals)
        for result, par in zip(results, pars):
            result.par_ns = par
        logger.debug(f"PAR computation: {len(deals)} deals in {time.time() - t0:.2f}s")

    def _process_trajectories(self, results: list) -> list:
        """Convert game results into PPO training data."""
        all_trajectories = []

        for result in results:
            returns = assign_rewards(result)
            is_ben_game = result.opponent_type == 'ben'

            for step, ret in zip(result.trajectory, returns):
                # Skip EW steps in BEN games — BenAgent returns
                # dummy log_prob=0.0, value=0.0 which would break PPO.
                if is_ben_game and step.player not in (0, 2):
                    continue

                advantage = ret - step.value_estimate
                is_bid = step.observation['phase'] == 'bidding'

                all_trajectories.append({
                    'observation': step.observation,
                    'action': step.action,
                    'old_log_prob': step.action_log_prob,
                    'return_': ret,
                    'advantage': advantage,
                    'is_bid': is_bid,
                })

        return all_trajectories

    def _evaluate(self, iteration: int):
        """Evaluate current model against random baseline using IMP scoring."""
        self.model.eval()
        t0 = time.time()

        rng = np.random.RandomState(42)
        n_games = self.training_config.eval_games
        eval_temp = self.training_config.eval_temperature

        # Generate all deals upfront and compute PAR in batch
        deals = [Deal.random(rng) for _ in range(n_games)]
        pars = compute_pars_batch(deals)

        nn_imps = []     # IMP score when NN plays NS
        rand_imps = []   # IMP score when Random plays NS

        for deal, par_ns in zip(deals, pars):
            # NN plays NS, Random plays EW
            agents = [
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # N
                RandomAgent(rng),                                    # E
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # S
                RandomAgent(rng),                                    # W
            ]
            game = Game(agents, deal)
            try:
                result = game.play()
                imp, _ = compute_reward(result.score_ns, par_ns)
                nn_imps.append(imp)
            except Exception:
                pass

            # Random plays NS, NN plays EW
            agents2 = [
                RandomAgent(rng),                                    # N
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # E
                RandomAgent(rng),                                    # S
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # W
            ]
            game2 = Game(agents2, deal)
            try:
                result2 = game2.play()
                # Random is NS here; NN is EW so NN's IMP = -imp_ns
                imp_ns, _ = compute_reward(result2.score_ns, par_ns)
                rand_imps.append(imp_ns)
            except Exception:
                pass

        avg_nn = np.mean(nn_imps) if nn_imps else 0.0
        avg_rand = np.mean(rand_imps) if rand_imps else 0.0
        elapsed = time.time() - t0

        logger.info(
            f"EVAL iter {iteration}: "
            f"nn_imp={avg_nn:+.1f} rand_imp={avg_rand:+.1f} "
            f"advantage={avg_nn - avg_rand:+.1f} "
            f"({n_games} games, {elapsed:.1f}s)"
        )

        self._wandb_log({
            'eval/nn_imp_vs_random': avg_nn,
            'eval/rand_imp_vs_random': avg_rand,
            'eval/nn_advantage_vs_random': avg_nn - avg_rand,
            'eval/games': n_games,
            'eval/elapsed_s': elapsed,
        }, step=iteration)

        if self.ben_models is not None:
            self._evaluate_vs_ben(iteration)

        self.model.train()

    def _evaluate_vs_ben(self, iteration: int):
        """Evaluate current model against BEN using paired IMP comparison."""
        from rlbridge.engine.ben_agent import BenAgent
        from compare import get_imps

        t0 = time.time()
        rng = np.random.RandomState(42)
        n_games = self.training_config.eval_games
        eval_temp = self.training_config.eval_temperature

        deals = [Deal.random(rng) for _ in range(n_games)]
        imp_advantages = []

        for deal in deals:
            # Match 1: NN as NS, BEN as EW
            agents1 = [
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # N
                BenAgent(self.ben_models, deal),                     # E
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # S
                BenAgent(self.ben_models, deal),                     # W
            ]
            try:
                r1 = Game(agents1, deal).play()
                score_ns_1 = r1.score_ns
            except Exception:
                continue

            # Match 2: BEN as NS, NN as EW
            agents2 = [
                BenAgent(self.ben_models, deal),                     # N
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # E
                BenAgent(self.ben_models, deal),                     # S
                NNAgent(self.model, self.model_config,
                        temperature=eval_temp, device=self.device),  # W
            ]
            try:
                r2 = Game(agents2, deal).play()
                score_ns_2 = r2.score_ns
            except Exception:
                continue

            imp = get_imps(score_ns_1, score_ns_2)
            imp_advantages.append(imp)

        avg_imp = np.mean(imp_advantages) if imp_advantages else 0.0
        elapsed = time.time() - t0

        logger.info(
            f"EVAL-BEN iter {iteration}: "
            f"vs_ben={avg_imp:+.2f} IMP/deal "
            f"({len(imp_advantages)} paired deals, {elapsed:.1f}s)"
        )

        self._wandb_log({
            'eval/vs_ben_imp': avg_imp,
            'eval/vs_ben_paired_deals': len(imp_advantages),
            'eval/vs_ben_elapsed_s': elapsed,
        }, step=iteration)

    def _checkpoint(self, iteration: int):
        """Save model checkpoint."""
        ckpt_dir = self.training_config.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)

        path = os.path.join(ckpt_dir, f'model_iter_{iteration:06d}.pt')
        torch.save({
            'iteration': iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.ppo.optimizer.state_dict(),
            'model_config': self.model_config,
            'training_config': self.training_config,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

"""
==============================================================================
dynamic_ace.py
==============================================================================

DynamicACE: The ACE orchestrator that uses the Multi-tier Dynamic Playbook.

Drop-in replacement for ace.py's ACE class.  Key differences:
  - self.playbook is a DynamicPlaybook instance (not a str)
  - Uses DynamicGenerator and DynamicCurator
  - Prompt construction is handled by DynamicPlaybook.assemble_prompt()
  - Curator writes directly to the vector store
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

from ace.core import Reflector, BulletpointAnalyzer, DynamicGenerator, DynamicCurator
from playbook_engine import DynamicPlaybook
from playbook_utils import extract_playbook_bullets
from logger import log_bullet_usage
from utils import initialize_clients, extract_answer, count_tokens, evaluate_test_set


class DynamicACE:
    """
    ACE system orchestrator using the Dynamic Playbook (Multi-tier Memory).

    The training loop is identical in structure to the original ACE class,
    but all playbook operations go through DynamicPlaybook instead of
    raw text manipulation.
    """

    def __init__(
        self,
        api_provider: str,
        generator_model: str,
        reflector_model: str,
        curator_model: str,
        max_tokens: int = 4096,
        initial_playbook: Optional[str] = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        persist_dir: Optional[str] = None,
    ):
        # Initialize API clients
        generator_client, reflector_client, curator_client = initialize_clients(api_provider)

        # Initialize agents (Dynamic versions)
        self.generator = DynamicGenerator(generator_client, api_provider, generator_model, max_tokens)
        self.reflector = Reflector(reflector_client, api_provider, reflector_model, max_tokens)
        self.curator = DynamicCurator(curator_client, api_provider, curator_model, max_tokens)

        self.max_tokens = max_tokens

        # Initialize DynamicPlaybook (Tier 1 + 2 + 3)
        self.playbook = DynamicPlaybook(
            embedding_model_name=embedding_model_name,
            persist_dir=persist_dir,
        )

        # Bootstrap from legacy text playbook if provided
        if initial_playbook and initial_playbook.strip():
            self.playbook.load_from_text(initial_playbook)
        
        # Keep a snapshot of best playbook (as text export for saving)
        self.best_playbook_text = self.playbook.export_to_text()

    # ------------------------------------------------------------------
    # Config helpers (same as original ACE)
    # ------------------------------------------------------------------
    def _extract_config_params(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'num_epochs': config.get('num_epochs', 1),
            'max_num_rounds': config.get('max_num_rounds', 3),
            'curator_frequency': config.get('curator_frequency', 1),
            'eval_steps': config.get('eval_steps', 100),
            'save_steps': config.get('save_steps', 50),
            'token_budget': config.get('playbook_token_budget', 80000),
            'task_name': config.get('task_name', 'default'),
            'use_json_mode': config.get('json_mode', False),
            'no_ground_truth': config.get('no_ground_truth', False),
            'save_dir': config.get('save_dir', './results'),
            'test_workers': config.get('test_workers', 20),
        }

    def _setup_paths(self, save_dir: str, task_name: str, mode: str):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_folder = f"dynamic_ace_run_{timestamp}_{task_name}_{mode}"
        save_path = os.path.join(save_dir, run_folder)
        os.makedirs(save_path, exist_ok=True)
        log_dir = os.path.join(save_path, "detailed_llm_logs")
        os.makedirs(log_dir, exist_ok=True)

        if mode == "eval_only":
            return save_path, log_dir

        usage_log_path = os.path.join(save_path, "bullet_usage_log.jsonl")
        playbook_dir = os.path.join(save_path, "intermediate_playbooks")
        os.makedirs(playbook_dir, exist_ok=True)
        return save_path, usage_log_path, playbook_dir, log_dir

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(
        self,
        mode: str,
        train_samples: Optional[List[Dict[str, Any]]] = None,
        val_samples: Optional[List[Dict[str, Any]]] = None,
        test_samples: Optional[List[Dict[str, Any]]] = None,
        data_processor=None,
        config: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if mode not in ['offline', 'online', 'eval_only']:
            raise ValueError(f"Invalid mode: {mode}")
        if mode == 'offline' and (train_samples is None or val_samples is None):
            raise ValueError("Offline mode requires train_samples and val_samples")
        if mode in ('online', 'eval_only') and test_samples is None:
            raise ValueError(f"{mode} mode requires test_samples")

        config_params = self._extract_config_params(config)
        save_dir = config_params['save_dir']
        task_name = config_params['task_name']

        if mode == 'eval_only':
            save_path, log_dir = self._setup_paths(save_dir, task_name, mode)
            usage_log_path = playbook_dir = None
        else:
            save_path, usage_log_path, playbook_dir, log_dir = self._setup_paths(save_dir, task_name, mode)

        # Save run config
        with open(os.path.join(save_path, "run_config.json"), "w") as f:
            json.dump({
                "task_name": task_name, "mode": mode,
                "engine": "DynamicPlaybook (Multi-tier Memory)",
                "generator_model": self.generator.model,
                "reflector_model": self.reflector.model,
                "curator_model": self.curator.model,
                "config": config,
            }, f, indent=2)

        print(f"\n{'='*60}")
        print(f"DYNAMIC ACE SYSTEM - {mode.upper().replace('_', ' ')} MODE")
        print(f"{'='*60}")
        print(f"Task: {task_name}")
        print(f"Playbook engine: DynamicPlaybook ({len(self.playbook)} rules)")
        print(f"{'='*60}\n")

        results = {}

        if mode == 'offline':
            if test_samples:
                initial = self._run_test(test_samples, data_processor, config, log_dir, save_path, "initial")
                results['initial_test_results'] = initial
                print(f"Initial Test Accuracy: {initial['accuracy']:.3f}\n")

            training = self._offline_train(
                train_samples, val_samples, data_processor, config,
                save_path, usage_log_path, playbook_dir, log_dir)
            results['training_results'] = training

            if test_samples:
                final = self._run_test(test_samples, data_processor, config, log_dir, save_path, "final")
                results['final_test_results'] = final
                print(f"Final Test Accuracy: {final['accuracy']:.3f}\n")

        elif mode == 'online':
            initial = self._run_test(test_samples, data_processor, config, log_dir, save_path, "initial")
            results['initial_test_results'] = initial
            online = self._online_train_and_test(
                test_samples, data_processor, config, save_path,
                usage_log_path, playbook_dir, log_dir)
            results['online_test_results'] = online

        else:  # eval_only
            test = self._run_test(test_samples, data_processor, config, log_dir, save_path, "test")
            results['test_results'] = test

        # Save results + playbook
        with open(os.path.join(save_path, "final_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        self.playbook.save(os.path.join(save_path, "dynamic_playbook"))

        # Also export legacy text format for compatibility
        with open(os.path.join(save_path, "final_playbook.txt"), "w", encoding="utf-8") as f:
            f.write(self.playbook.export_to_text())

        print(f"\n{'='*60}")
        print(f"RUN COMPLETE — Results saved to: {save_path}")
        print(f"{'='*60}\n")
        return results

    # ------------------------------------------------------------------
    # Test helper
    # ------------------------------------------------------------------
    def _run_test(self, test_samples, data_processor, config, log_dir, save_path, prefix):
        config_params = self._extract_config_params(config)
        use_json_mode = config_params['use_json_mode']
        test_workers = config_params['test_workers']

        # Export playbook as text for the standard evaluate_test_set
        # (it expects a string playbook; DynamicGenerator.generate() also
        #  accepts the DynamicPlaybook directly, but evaluate_test_set passes
        #  it as the `playbook` kwarg to generator.generate()).
        # We use the text export here for compatibility with evaluate_test_set.
        playbook_text = self.playbook.export_to_text()

        test_results, test_error_log = evaluate_test_set(
            data_processor, self.generator, self.playbook,
            test_samples, self.max_tokens, log_dir,
            max_workers=test_workers, use_json_mode=use_json_mode,
        )

        with open(os.path.join(save_path, f"{prefix}_test_results.json"), "w") as f:
            json.dump({"test_results": test_results, "error_log": test_error_log}, f, indent=2)

        return test_results

    # ------------------------------------------------------------------
    # Training loop (single sample)
    # ------------------------------------------------------------------
    def _train_single_sample(
        self, task_dict, data_processor, step_id, epoch, step,
        usage_log_path, log_dir, config_params, total_samples
    ):
        max_num_rounds = config_params['max_num_rounds']
        curator_frequency = config_params['curator_frequency']
        token_budget = config_params['token_budget']
        use_json_mode = config_params['use_json_mode']
        no_ground_truth = config_params['no_ground_truth']

        question = task_dict.get("question", "")
        context = task_dict.get("context", "")
        target = task_dict.get("target", "")

        # Step 1: Initial generation
        print("Generating initial answer (Dynamic Playbook) ...")
        gen_response, bullet_ids, _ = self.generator.generate(
            question=question, playbook=self.playbook, context=context,
            reflection="(empty)", use_json_mode=use_json_mode,
            call_id=f"{step_id}_gen_initial", log_dir=log_dir,
        )

        final_answer = extract_answer(gen_response)
        is_correct = data_processor.answer_is_correct(final_answer, target)
        pre_train_answer = final_answer
        print(f"Correct: {is_correct}")

        # Log bullet usage
        playbook_text = self.playbook.export_to_text()
        log_bullet_usage(usage_log_path, epoch, step, task_dict, bullet_ids,
                         playbook=playbook_text, is_correct=is_correct)

        tracking = {
            "pre_train_result": {
                "final_answer": final_answer,
                "is_correct": is_correct,
                "playbook_num_rules": len(self.playbook),
            }
        }

        reflection_content = "(empty)"

        # Step 2: Reflect & re-generate
        if not is_correct:
            for rnd in range(max_num_rounds):
                print(f"Reflection round {rnd + 1}/{max_num_rounds}")
                playbook_bullets = extract_playbook_bullets(playbook_text, bullet_ids)

                reflection_content, bullet_tags, _ = self.reflector.reflect(
                    question=question, reasoning_trace=gen_response,
                    predicted_answer=final_answer,
                    ground_truth=target if not no_ground_truth else None,
                    environment_feedback="Predicted answer does not match ground truth",
                    bullets_used=playbook_bullets,
                    use_ground_truth=not no_ground_truth,
                    use_json_mode=use_json_mode,
                    call_id=f"{step_id}_round_{rnd}", log_dir=log_dir,
                )

                # Update counts in vector store
                if bullet_tags:
                    for tag in bullet_tags:
                        if isinstance(tag, dict):
                            bid = tag.get('id') or tag.get('bullet', '')
                            tv = tag.get('tag', 'neutral')
                            if bid:
                                self.playbook.update_rule_counts(bid, tv)

                gen_response, bullet_ids, _ = self.generator.generate(
                    question=question, playbook=self.playbook, context=context,
                    reflection=reflection_content, use_json_mode=use_json_mode,
                    call_id=f"{step_id}_post_reflect_round_{rnd}", log_dir=log_dir,
                )
                final_answer = extract_answer(gen_response)
                if data_processor.answer_is_correct(final_answer, target):
                    print(f"Corrected after reflection round {rnd + 1}!")
                    is_correct = True
                    break
        else:
            playbook_bullets = extract_playbook_bullets(playbook_text, bullet_ids)
            reflection_content, bullet_tags, _ = self.reflector.reflect(
                question=question, reasoning_trace=gen_response,
                predicted_answer=final_answer,
                ground_truth=target if not no_ground_truth else None,
                environment_feedback="Predicted answer matches ground truth",
                bullets_used=playbook_bullets,
                use_ground_truth=not no_ground_truth,
                use_json_mode=use_json_mode,
                call_id=f"{step_id}_reflect_on_correct", log_dir=log_dir,
            )
            if bullet_tags:
                for tag in bullet_tags:
                    if isinstance(tag, dict):
                        bid = tag.get('id') or tag.get('bullet', '')
                        tv = tag.get('tag', 'neutral')
                        if bid:
                            self.playbook.update_rule_counts(bid, tv)

        # Step 3: Curator
        if step % curator_frequency == 0:
            print(f"\n--- Running DynamicCurator at step {step} ---")
            applied, operations, _ = self.curator.curate(
                playbook=self.playbook,
                recent_reflection=reflection_content,
                question_context=context,
                current_step=step,
                total_samples=total_samples,
                token_budget=token_budget,
                use_ground_truth=not no_ground_truth,
                use_json_mode=use_json_mode,
                call_id=step_id,
                log_dir=log_dir,
            )
            print(f"  Curator applied {applied} operations. Playbook now has {len(self.playbook)} rules.")

        # Step 4: Post-curator generation
        gen_response, _, _ = self.generator.generate(
            question=question, playbook=self.playbook, context=context,
            reflection="(empty)", use_json_mode=use_json_mode,
            call_id=f"{step_id}_post_curate", log_dir=log_dir,
        )
        final_answer = extract_answer(gen_response)
        post_train_answer = final_answer
        post_correct = data_processor.answer_is_correct(final_answer, target)

        tracking["post_train_result"] = {
            "final_answer": final_answer,
            "is_correct": post_correct,
            "playbook_num_rules": len(self.playbook),
        }
        return pre_train_answer, post_train_answer, tracking

    # ------------------------------------------------------------------
    # Offline training loop
    # ------------------------------------------------------------------
    def _offline_train(
        self, train_samples, val_samples, data_processor, config,
        save_path, usage_log_path, playbook_dir, log_dir,
    ):
        config_params = self._extract_config_params(config)
        num_epochs = config_params['num_epochs']
        eval_steps = config_params['eval_steps']
        save_steps = config_params['save_steps']
        test_workers = config_params['test_workers']
        use_json_mode = config_params['use_json_mode']
        curator_frequency = config_params['curator_frequency']

        results = []
        best_accuracy = 0.0

        print(f"Epochs: {num_epochs}, Train: {len(train_samples)}, Val: {len(val_samples)}")
        print(f"Curator freq: {curator_frequency}, Eval freq: {eval_steps}\n")

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*60}\nEPOCH {epoch}/{num_epochs}\n{'='*60}")

            pre_answers, post_answers, targets_list = [], [], []

            for step, task_dict in enumerate(train_samples, 1):
                print(f"\n--- Step {step}/{len(train_samples)} ---")
                target = task_dict.get("target", "")

                pre, post, tracking = self._train_single_sample(
                    task_dict, data_processor,
                    step_id=f"train_e_{epoch}_s_{step}",
                    epoch=epoch, step=step,
                    usage_log_path=usage_log_path, log_dir=log_dir,
                    config_params=config_params,
                    total_samples=len(train_samples),
                )

                pre_answers.append(pre)
                post_answers.append(post)
                targets_list.append(target)

                # Save intermediate
                if step % save_steps == 0:
                    pb_path = os.path.join(playbook_dir, f"epoch_{epoch}_step_{step}_playbook.txt")
                    with open(pb_path, "w", encoding="utf-8") as f:
                        f.write(self.playbook.export_to_text())
                    self.playbook.save(os.path.join(playbook_dir, f"epoch_{epoch}_step_{step}_dynamic"))

                # Periodic eval
                if step % eval_steps == 0:
                    print(f"\n{'='*40}\nEVALUATION at epoch {epoch} step {step}\n{'='*40}")
                    pre_acc = data_processor.evaluate_accuracy(pre_answers, targets_list)
                    post_acc = data_processor.evaluate_accuracy(post_answers, targets_list)

                    val_results = {}
                    if val_samples:
                        val_results, _ = evaluate_test_set(
                            data_processor, self.generator, self.playbook,
                            val_samples, self.max_tokens, log_dir,
                            max_workers=test_workers, use_json_mode=use_json_mode,
                        )

                    result = {
                        "epoch": epoch, "step": step,
                        "train_result": {"pre_train_accuracy": pre_acc, "post_train_accuracy": post_acc},
                        "val_result": val_results,
                        "playbook_num_rules": len(self.playbook),
                        "playbook_stats": self.playbook.get_stats(),
                    }
                    results.append(result)

                    if val_results:
                        acc = val_results["accuracy"]
                        if acc > best_accuracy:
                            best_accuracy = acc
                            self.best_playbook_text = self.playbook.export_to_text()
                            print(f"🎉 New best accuracy: {best_accuracy:.3f}")

                    with open(os.path.join(save_path, "train_results.json"), "w") as f:
                        json.dump({"best_accuracy": best_accuracy, "results": results}, f, indent=2)

                sleep_s = config.get('sleep_between_steps', 0)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        return {"best_validation_accuracy": best_accuracy, "results": results}

    # ------------------------------------------------------------------
    # Online train & test (placeholder — mirrors original structure)
    # ------------------------------------------------------------------
    def _online_train_and_test(
        self, test_samples, data_processor, config,
        save_path, usage_log_path, playbook_dir, log_dir,
    ):
        config_params = self._extract_config_params(config)
        use_json_mode = config_params['use_json_mode']
        test_workers = config_params['test_workers']

        # Simple online loop: train on each sample then re-test
        for step, task_dict in enumerate(test_samples, 1):
            print(f"\n--- Online step {step}/{len(test_samples)} ---")
            self._train_single_sample(
                task_dict, data_processor,
                step_id=f"online_s_{step}",
                epoch=1, step=step,
                usage_log_path=usage_log_path, log_dir=log_dir,
                config_params=config_params,
                total_samples=len(test_samples),
            )

        # Final test
        final = self._run_test(test_samples, data_processor, config, log_dir, save_path, "final")
        return final

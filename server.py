"""
server.py
---------
Flower FL server implementing FedAvg aggregation.

Run:  python server.py [--rounds 5] [--num_clients 3] [--port 8080]
"""

import argparse
import json
import os
import time
from typing import List, Tuple, Optional, Dict, Any
from collections import OrderedDict

import numpy as np
import flwr as fl
from flwr.common import (
    Parameters, FitRes, EvaluateRes, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
    FitIns, EvaluateIns,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from model import build_model, get_weights, set_weights
from utils import log, save_results, SECURE_AGG_NOTE

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# â”€â”€ round-history store (written to disk for the dashboard) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ROUND_LOG_PATH = os.path.join(RESULTS_DIR, "federated_rounds.json")


def _load_round_log() -> List[Dict]:
    if os.path.exists(ROUND_LOG_PATH):
        with open(ROUND_LOG_PATH) as f:
            return json.load(f)
    return []


def _save_round_log(data: List[Dict]):
    with open(ROUND_LOG_PATH, "w") as f:
        json.dump(data, f, indent=2)


# â”€â”€ custom FedAvg strategy with logging â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class SleepFedAvg(FedAvg):
    """
    Extended FedAvg that:
      1. Logs per-round metrics to console and disk.
      2. Saves the final aggregated model weights.
      3. Prints a note about Secure Aggregation.

    Secure Aggregation note
    -----------------------
    In this simulation the server receives plain-text weight arrays.
    In a production deployment you would use:
      â€¢ Pairwise masking (SecAgg protocol by Bonawitz et al., 2017)
      â€¢ Homomorphic Encryption (CKKS / BFV schemes)
      â€¢ Trusted Execution Environments (Intel SGX)
    See utils.SECURE_AGG_NOTE for a full explanation.
    """

    def __init__(self, num_rounds: int, **kwargs):
        super().__init__(**kwargs)
        self.num_rounds = num_rounds
        self.round_history: List[Dict] = []
        print(SECURE_AGG_NOTE)

    # â”€â”€ aggregate fit results (FedAvg) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        log(f"Round {server_round}/{self.num_rounds} â€“ aggregating "
            f"{len(results)} client updates â€¦")

        # â”€â”€ weighted average of weights â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Each client sends (weights, num_examples).
        # FedAvg: w_global = Î£ (n_i / N) * w_i
        total_examples = sum(fit_res.num_examples for _, fit_res in results)
        aggregated = None

        for _, fit_res in results:
            client_weights = parameters_to_ndarrays(fit_res.parameters)
            n = fit_res.num_examples
            if aggregated is None:
                aggregated = [w * (n / total_examples) for w in client_weights]
            else:
                aggregated = [
                    agg + w * (n / total_examples)
                    for agg, w in zip(aggregated, client_weights)
                ]

        # â”€â”€ collect metrics from clients â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        client_metrics = [fit_res.metrics for _, fit_res in results]
        avg_loss = float(np.mean([m.get("loss", 0) for m in client_metrics]))
        avg_q_acc = float(np.mean([m.get("quality_acc", 0) for m in client_metrics]))
        avg_i_acc = float(np.mean([m.get("insomnia_acc", 0) for m in client_metrics]))

        round_data = {
            "round": server_round,
            "num_clients": len(results),
            "total_examples": total_examples,
            "avg_loss": round(avg_loss, 4),
            "avg_quality_acc": round(avg_q_acc, 4),
            "avg_insomnia_acc": round(avg_i_acc, 4),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.round_history.append(round_data)
        _save_round_log(self.round_history)

        log(f"  loss={avg_loss:.4f} | quality_acc={avg_q_acc:.4f} | "
            f"insomnia_acc={avg_i_acc:.4f}")

        # â”€â”€ save global model after last round â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if server_round == self.num_rounds:
            model = build_model()
            set_weights(model, aggregated)
            import torch
            path = os.path.join(RESULTS_DIR, "federated_model.pt")
            torch.save(model.state_dict(), path)
            log(f"Global model saved â†’ {path}")

            # persist final summary
            save_results(
                {
                    "model": "federated",
                    "rounds": self.num_rounds,
                    "round_history": self.round_history,
                    "final_quality_acc": avg_q_acc,
                    "final_insomnia_acc": avg_i_acc,
                },
                "federated_results.json",
            )

        return ndarrays_to_parameters(aggregated), {}

    def aggregate_evaluate(self, server_round, results, failures):
        if not results:
            return None, {}
        avg_loss = float(np.mean([r.loss for _, r in results]))
        log(f"Round {server_round} â€“ eval loss={avg_loss:.4f}")
        return avg_loss, {}


# â”€â”€ entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    parser = argparse.ArgumentParser(description="FL Server")
    parser.add_argument("--rounds",      type=int, default=10,   help="Number of FL rounds")
    parser.add_argument("--num_clients", type=int, default=3,    help="Min clients per round")
    parser.add_argument("--port",        type=int, default=8080, help="gRPC port")
    args = parser.parse_args()

    # clear previous round log
    if os.path.exists(ROUND_LOG_PATH):
        os.remove(ROUND_LOG_PATH)

    # initialise global model weights
    init_model = build_model()
    init_params = ndarrays_to_parameters(get_weights(init_model))

    strategy = SleepFedAvg(
        num_rounds=args.rounds,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.num_clients,
        min_evaluate_clients=args.num_clients,
        min_available_clients=args.num_clients,
        initial_parameters=init_params,
    )

    print("=" * 60)
    print(f"  FL Server  |  rounds={args.rounds}  |  min_clients={args.num_clients}")
    print(f"  Listening on 0.0.0.0:{args.port}")
    print("=" * 60)

    fl.server.start_server(
        server_address=f"0.0.0.0:{args.port}",
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()


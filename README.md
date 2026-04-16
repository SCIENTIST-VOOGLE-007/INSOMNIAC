# Privacy-Preserving Sleep Health Risk Analysis using Federated Learning

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess dataset (generates client partitions)
```bash
python preprocessing.py
```

### 3. Train centralized baseline
```bash
python centralized.py
```

### 4. Run Federated Learning (4 separate terminals)

**Terminal 1 – Server**
```bash
python server.py --rounds 5 --num_clients 3
```

**Terminal 2**
```bash
python client.py --client_id 1
```

**Terminal 3**
```bash
python client.py --client_id 2
```

**Terminal 4**
```bash
python client.py --client_id 3
```

### 5. Launch dashboard
```bash
streamlit run app.py
```

---

## File Structure

| File | Purpose |
|------|---------|
| `preprocessing.py` | Data loading, encoding, scaling, partitioning |
| `model.py` | Shared MLP architecture (PyTorch) |
| `utils.py` | Metrics, DP noise, training helpers |
| `centralized.py` | Baseline centralized training |
| `server.py` | Flower FL server with FedAvg |
| `client.py` | Flower FL client with DP noise |
| `app.py` | Streamlit dashboard |

## Options

```bash
python server.py --rounds 10 --num_clients 5 --port 8080
python client.py --client_id 1 --server 127.0.0.1:8080
```

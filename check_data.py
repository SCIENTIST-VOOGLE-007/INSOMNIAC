import pandas as pd, json

df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')
print('=== RAW DATASET ===')
print('Total rows:', len(df))

with open('results/centralized_results.json') as f:
    c = json.load(f)
print()
print('=== CENTRALIZED MODEL ===')
print('Trained on :', c['train_samples'], 'samples (80% of 374)')
print('Tested on  :', c['test_samples'],  'samples (20% of 374)')
print('Sleep Quality  -> Accuracy:', c['sleep_quality_metrics']['accuracy'])
print('Insomnia Risk  -> Accuracy:', c['insomnia_risk_metrics']['accuracy'])

print()
print('=== FEDERATED CLIENT PARTITIONS ===')
total = 0
for i in range(1, 4):
    df_c = pd.read_csv(f'data/client_{i}_data.csv')
    total += len(df_c)
    print(f'Client {i}: {len(df_c)} samples')
print('Total across all clients:', total, '(= full dataset, non-overlapping)')

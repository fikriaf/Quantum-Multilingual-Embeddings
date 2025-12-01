import json

# Load existing notebook
with open('Quantum_NLP_Complete.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Load Python code
with open('quantum_nlp_complete.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add cells for each class
classes = ['DatasetLoader', 'EmbeddingExtractor', 'DimensionalityReducer', 
           'QuantumEncoder', 'HybridQuantumModel', 'QuantumTrainer',
           'ClassicalBaseline', 'Evaluator', 'Visualizer']

for cls in classes:
    start = code.find(f'class {cls}')
    if start == -1:
        continue
    
    # Find end (next class or function)
    end = len(code)
    for next_cls in classes:
        next_start = code.find(f'class {next_cls}', start + 1)
        if next_start != -1 and next_start < end:
            end = next_start
    
    func_start = code.find('\ndef run_complete_pipeline', start)
    if func_start != -1 and func_start < end:
        end = func_start
    
    class_code = code[start:end].strip()
    
    # Add markdown
    nb['cells'].append({
        'cell_type': 'markdown',
        'metadata': {},
        'source': [f'## {cls}']
    })
    
    # Add code
    nb['cells'].append({
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': class_code.split('\n')
    })

# Add main pipeline
start = code.find('def run_complete_pipeline')
end = code.find('\nif __name__')
pipeline = code[start:end].strip()

nb['cells'].append({
    'cell_type': 'markdown',
    'metadata': {},
    'source': ['## Main Pipeline']
})

nb['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': pipeline.split('\n')
})

# Add execute cell
nb['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': ['results = run_complete_pipeline()']
})

# Save
with open('Quantum_NLP_Complete.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print(f'✓ Total cells: {len(nb["cells"])}')

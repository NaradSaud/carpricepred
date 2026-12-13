"""Execute the repository's trusted preprocessing notebook in its own process."""
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent / 'notebook')
    notebook = json.loads(Path('load_clean_split.ipynb').read_text())
    scope = {'display': print, '__name__': '__main__'}
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), f'load_clean_split cell {i}', 'exec'), scope)

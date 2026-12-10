"""Package this steering project for Google Colab, excluding local environments and models."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
DEST = Path('E:/steering_colab_project.zip')
DATA = ROOT / 'DataSet' / '07012018'

required = [ROOT / 'src' / 'model.py', ROOT / 'src' / 'dataset.py', DATA / 'data.txt', DATA / 'data']
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError('Missing required project files:\n' + '\n'.join(missing))

files = []
for folder in (ROOT / 'src', ROOT / 'scripts'):
    if folder.exists():
        files.extend(p for p in folder.rglob('*.py') if '__pycache__' not in p.parts)
files.extend(p for p in DATA.rglob('*') if p.is_file())

split_dirs = ('outputs/splits', 'outputs/split', 'output/splits', 'output/split')
split_found = False
for folder_name in split_dirs:
    folder = ROOT / folder_name
    if folder.is_dir():
        split_files = [p for p in folder.rglob('*.csv') if p.is_file()]
        if split_files:
            split_found = True
            files.extend(split_files)
if not split_found:
    raise FileNotFoundError('No split CSV found under outputs/splits or output/split. Run split_data.py first.')

for fname in ('requirements.txt',):
    if (ROOT / fname).is_file():
        files.append(ROOT / fname)

files = sorted(set(files))
DEST.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(DEST, 'w', compression=ZIP_STORED, allowZip64=True) as archive:
    for idx, file in enumerate(files, 1):
        archive.write(file, arcname=file.relative_to(ROOT))
        if idx % 10000 == 0:
            print(f'Packed {idx}/{len(files)} files')

print(f'Created: {DEST}')
print(f'Files: {len(files)}')
print(f'Size: {DEST.stat().st_size / (1024**3):.2f} GB')

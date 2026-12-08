"""
Prépare le zip à envoyer au professeur : livraison/DQN-Antennes_livrable.zip, qui contient un seul dossier livrable/ :
    les 3 scripts + les fichiers nécessaires pour que test_model_DQN.py se lance tout de suite et redonne nos résultats
    (sorties de cas_test_RL.py, modèle entraîné dqn_model.pth et sa configuration dqn_config.json).
Le professeur peut aussi tout relancer dans l'ordre : chaque script régénère ses fichiers dans le dossier.

Lancement : .venv\\Scripts\\python.exe outils\\preparer_livraison.py   (à faire après les 3 scripts de livrable/)
"""
import os
import shutil
import zipfile

racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
livrable = os.path.join(racine, 'livrable')
dossier_livraison = os.path.join(racine, 'livraison')
dossier = os.path.join(dossier_livraison, 'livrable')

SCRIPTS = ['cas_test_RL.py', 'DQN_training.py', 'test_model_DQN.py']
# fichiers nécessaires pour lancer test_model_DQN.py sans refaire les étapes 1 et 2 :
#   toutes les sorties de cas_test_RL.py (5 matrices, .npy et .mat) + le modèle entraîné et sa configuration
NECESSAIRES_TEST = [f'cas_test{suffixe}{ext}' for suffixe in ['', '_architectures_optimales', '_difficulte',
                                                              '_references', '_references_architectures']
                    for ext in ['.npy', '.mat']] + ['dqn_model.pth', 'dqn_config.json']

# --- contrôle : tout ce qu'il faut est là ---
manquants = [f for f in SCRIPTS + NECESSAIRES_TEST if not os.path.isfile(os.path.join(livrable, f))]
if manquants:
    raise SystemExit(f"❌ fichiers manquants : {manquants} (lancer d'abord les scripts de livrable/)")

# --- construction du dossier (on repart de zéro) ---
shutil.rmtree(dossier_livraison, ignore_errors=True)
os.makedirs(dossier)
for f in SCRIPTS + NECESSAIRES_TEST:
    shutil.copy2(os.path.join(livrable, f), dossier)

# --- zip (le dossier livrable/ est à la racine de l'archive) ---
chemin_zip = os.path.join(dossier_livraison, 'DQN-Antennes_livrable.zip')
with zipfile.ZipFile(chemin_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(dossier)):
        z.write(os.path.join(dossier, f), os.path.join('livrable', f))

# --- bilan ---
for f in sorted(os.listdir(dossier)):
    print(f"livrable/{f:45s} {os.path.getsize(os.path.join(dossier, f)) / 1024:8.1f} Ko")
print(f"\n✅ {chemin_zip} ({os.path.getsize(chemin_zip) / 1024 / 1024:.2f} Mo)")

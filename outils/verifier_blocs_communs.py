"""
verifier_blocs_communs.py — vérifie que toutes les copies de chaque BLOC COMMUN sont identiques.

Parcourt les fichiers .py de livrable/ et outils/, extrait chaque bloc délimité par
    # ===== BLOC COMMUN : <nom> — ... =====
    ...
    # ===== FIN BLOC COMMUN =====
et compare toutes les copies d'un même bloc, caractère par caractère (seules les fins de ligne sont normalisées).
Vérifie aussi que la fonction du professeur est bien une copie mot pour mot de prof/test_model_FFNN.py.

Lancer :  .venv\\Scripts\\python.exe outils\\verifier_blocs_communs.py   (code de sortie 1 en cas d'échec)
"""
import os
import re
import sys
import difflib

# affichage des accents et des flèches même si la sortie est redirigée (console Windows en cp1252)
sys.stdout.reconfigure(encoding="utf-8")

script_dir = os.path.dirname(os.path.abspath(__file__))
racine = os.path.dirname(script_dir)
dossiers = ["livrable", "outils"]

debut_re = re.compile(r"^# ===== BLOC COMMUN : (\S+) .*=====\s*$")
fin_re = re.compile(r"^# ===== FIN BLOC COMMUN =====\s*$")


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def extraire_blocs(chemin):
    """Retourne ({nom: texte du bloc}, [erreurs])."""
    blocs, erreurs = {}, []
    nom, lignes, debut = None, [], 0
    for num, ligne in enumerate(lire(chemin).split("\n"), start=1):
        m = debut_re.match(ligne)
        if m:
            if nom is not None:
                erreurs.append(f"ligne {num} : bloc '{m.group(1)}' ouvert alors que '{nom}' (ligne {debut}) n'est pas fermé")
            nom, lignes, debut = m.group(1), [ligne], num
        elif fin_re.match(ligne):
            if nom is None:
                erreurs.append(f"ligne {num} : FIN BLOC COMMUN sans début")
                continue
            lignes.append(ligne)
            if nom in blocs:
                erreurs.append(f"bloc '{nom}' présent deux fois")
            blocs[nom] = "\n".join(lignes)
            nom = None
        elif nom is not None:
            lignes.append(ligne)
    if nom is not None:
        erreurs.append(f"bloc '{nom}' (ligne {debut}) jamais fermé")
    return blocs, erreurs


copies = {}      # nom du bloc -> {fichier: texte}
ok = True
moi = os.path.abspath(__file__)
for dossier in dossiers:
    chemin_dossier = os.path.join(racine, dossier)
    for fichier in sorted(os.listdir(chemin_dossier)):
        chemin = os.path.join(chemin_dossier, fichier)
        if not fichier.endswith(".py") or os.path.abspath(chemin) == moi:
            continue
        blocs, erreurs = extraire_blocs(chemin)
        rel = f"{dossier}/{fichier}"
        for e in erreurs:
            print(f"[FAIL] {rel} : {e}")
            ok = False
        for nom, texte in blocs.items():
            copies.setdefault(nom, {})[rel] = texte

if not copies:
    print("[FAIL] aucun BLOC COMMUN trouvé")
    ok = False

for nom, par_fichier in sorted(copies.items()):
    fichiers = list(par_fichier)
    reference = par_fichier[fichiers[0]]
    differents = [f for f in fichiers[1:] if par_fichier[f] != reference]
    if differents:
        ok = False
        print(f"[FAIL] bloc '{nom}' : copies différentes")
        for f in differents:
            diff = difflib.unified_diff(reference.split("\n"), par_fichier[f].split("\n"),
                                        fichiers[0], f, lineterm="", n=1)
            print("\n".join(list(diff)[:20]))
    else:
        print(f"[PASS] bloc '{nom}' : {len(fichiers)} copie(s) identique(s) → {', '.join(fichiers)}")

# --- La fonction du professeur doit être une copie mot pour mot ---
texte_prof = lire(os.path.join(racine, "prof", "test_model_FFNN.py"))
debut = texte_prof.index("def calcul_AF_performance_metrics(")
fin_marque = "return AF_dB_az, HPBW, maxVal_non_norm, true_SSL_gain"
fonction_prof = texte_prof[debut:texte_prof.index(fin_marque, debut) + len(fin_marque)]
for f, texte in copies.get("calcul_AF_performance_metrics", {}).items():
    if fonction_prof in texte:
        print(f"[PASS] {f} : calcul_AF_performance_metrics identique mot pour mot à prof/test_model_FFNN.py")
    else:
        ok = False
        print(f"[FAIL] {f} : calcul_AF_performance_metrics différente de prof/test_model_FFNN.py")

print("\nBILAN :", "tous les blocs communs sont identiques" if ok else "ÉCHEC")
sys.exit(0 if ok else 1)

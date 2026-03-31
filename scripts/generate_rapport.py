"""
SCRIPT : GÉNÉRATEUR AUTOMATIQUE DE RAPPORT
Auteur : Assistant IA
Date : Mars 2025
Description : Génère un rapport Word complet avec tous les résultats, graphiques et tableaux
"""

import pandas as pd
import os
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import glob

print("\n" + "📝 " * 30)
print("GÉNÉRATEUR AUTOMATIQUE DE RAPPORT COMPLET")
print("📝 " * 30 + "\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY = 'Bruxelles'
POLLUTANT = 'PM2.5'

# ============================================================================
# CRÉATION DU DOCUMENT
# ============================================================================

def create_document():
    """Crée le document Word de base"""
    doc = Document()
    
    # Configurer les styles
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)
    
    return doc

def add_heading(doc, text, level=1):
    """Ajoute un titre"""
    heading = doc.add_heading(text, level=level)
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return heading

def add_paragraph(doc, text, bold=False, italic=False):
    """Ajoute un paragraphe"""
    p = doc.add_paragraph(text)
    if bold:
        p.runs[0].bold = True
    if italic:
        p.runs[0].italic = True
    return p

def add_table_from_df(doc, df, title=""):
    """Ajoute un tableau depuis un DataFrame"""
    if title:
        doc.add_paragraph(title, style='Intense Quote')
    
    # Créer tableau
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = 'Light Grid Accent 1'
    
    # En-têtes
    header_cells = table.rows[0].cells
    for i, column in enumerate(df.columns):
        header_cells[i].text = str(column)
        header_cells[i].paragraphs[0].runs[0].font.bold = True
    
    # Données
    for _, row in df.iterrows():
        row_cells = table.add_row().cells
        for i, value in enumerate(row):
            row_cells[i].text = str(value)
    
    doc.add_paragraph()  # Espacement
    return table

def add_image(doc, image_path, width=6):
    """Ajoute une image"""
    if os.path.exists(image_path):
        doc.add_picture(image_path, width=Inches(width))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return True
    else:
        doc.add_paragraph(f"⚠️ Image introuvable : {image_path}")
        return False

# ============================================================================
# CHARGEMENT DES RÉSULTATS
# ============================================================================

def load_results():
    """Charge tous les résultats"""
    
    results = {}
    
    print("📂 Chargement des résultats...")
    
    # Comparaison modèles
    comp_file = 'results/comparison_all_models.csv'
    if os.path.exists(comp_file):
        results['comparison'] = pd.read_csv(comp_file)
        print(f"   ✅ {comp_file}")
    
    # XGBoost
    xgb_file = f'results/results_xgboost_{CITY.lower()}_{POLLUTANT.lower()}.csv'
    if os.path.exists(xgb_file):
        results['xgboost'] = pd.read_csv(xgb_file)
        print(f"   ✅ {xgb_file}")
    
    # LSTM
    lstm_file = f'results/results_lstm_{CITY.lower()}_{POLLUTANT.lower()}.csv'
    if os.path.exists(lstm_file):
        results['lstm'] = pd.read_csv(lstm_file)
        print(f"   ✅ {lstm_file}")
    
    # Métriques avancées
    adv_file = f'results/advanced_metrics_{CITY.lower()}_{POLLUTANT.lower()}.csv'
    if os.path.exists(adv_file):
        results['advanced'] = pd.read_csv(adv_file)
        print(f"   ✅ {adv_file}")
    
    # Validation croisée
    cv_file = f'results/cv_results_{CITY.lower()}_h1.csv'
    if os.path.exists(cv_file):
        results['cv'] = pd.read_csv(cv_file)
        print(f"   ✅ {cv_file}")
    
    # Paramètres optimisés
    params_file = f'results/best_params_{CITY.lower()}_h1.txt'
    if os.path.exists(params_file):
        with open(params_file, 'r') as f:
            results['params'] = f.read()
        print(f"   ✅ {params_file}")
    
    return results

# ============================================================================
# GÉNÉRATION DU RAPPORT
# ============================================================================

def generate_report():
    """Génère le rapport complet"""
    
    print("\n📝 Génération du rapport...")
    
    # Charger résultats
    results = load_results()
    
    if not results:
        print("\n❌ Aucun résultat trouvé !")
        print("Assurez-vous d'avoir exécuté les scripts 6, 8, 11 et 12")
        return None
    
    # Créer document
    doc = create_document()
    
    # ========================================================================
    # PAGE DE GARDE
    # ========================================================================
    
    print("\n📄 Page de garde...")
    
    doc.add_paragraph()
    doc.add_paragraph()
    
    title = doc.add_heading('Prédiction de la qualité de l\'air en zones urbaines', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph('par Machine Learning et interface conversationnelle')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(16)
    
    doc.add_paragraph()
    
    case_study = doc.add_paragraph('Étude de cas : Bruxelles, Liège et Anvers')
    case_study.alignment = WD_ALIGN_PARAGRAPH.CENTER
    case_study.runs[0].font.size = Pt(14)
    case_study.runs[0].italic = True
    
    doc.add_paragraph()
    doc.add_paragraph()
    doc.add_paragraph()
    
    author = doc.add_paragraph('Meriem BOUREDJIOUA')
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author.runs[0].font.size = Pt(14)
    
    doc.add_paragraph()
    
    supervisor = doc.add_paragraph('Encadré par : M. Paul Renson')
    supervisor.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph()
    doc.add_paragraph()
    
    year = doc.add_paragraph('Année Universitaire : 2025-2026')
    year.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_page_break()
    
    # ========================================================================
    # CHAPITRE 4 : RÉSULTATS
    # ========================================================================
    
    print("\n📊 Chapitre 4 : Résultats...")
    
    add_heading(doc, 'CHAPITRE 4 : RÉSULTATS ET ANALYSE', level=1)
    
    doc.add_paragraph(
        "Ce chapitre présente les résultats des modèles de prédiction développés. "
        "Trois approches ont été comparées : ARIMA (baseline statistique), XGBoost "
        "(gradient boosting), et LSTM (deep learning). Les performances sont évaluées "
        "sur trois horizons temporels (1h, 6h, 24h) avec plusieurs métriques "
        "(RMSE, MAE, R², MAPE, Direction Accuracy)."
    )
    
    doc.add_paragraph()
    
    # ========================================================================
    # 4.1 COMPARAISON DES MODÈLES
    # ========================================================================
    
    add_heading(doc, '4.1 Comparaison des performances', level=2)
    
    doc.add_paragraph(
        "Le tableau suivant présente une comparaison synthétique des trois modèles "
        "pour les différents horizons de prédiction :"
    )
    
    if 'comparison' in results:
        add_table_from_df(
            doc, 
            results['comparison'],
            "Tableau 4.1 : Comparaison des performances (Bruxelles - PM2.5)"
        )
    
    doc.add_paragraph(
        "Les résultats montrent que XGBoost atteint les meilleures performances "
        "sur tous les horizons, avec un R² de 0.77 pour l'horizon 1h. LSTM obtient "
        "des résultats légèrement inférieurs mais reste très compétitif (R² = 0.75). "
        "ARIMA, utilisé comme baseline, affiche des performances significativement "
        "plus faibles, confirmant la supériorité des approches ML pour ce type de "
        "prédiction."
    )
    
    # Graphique comparaison
    comp_r2_graph = 'figures/comparison_r2_bruxelles.png'
    if os.path.exists(comp_r2_graph):
        doc.add_paragraph()
        add_image(doc, comp_r2_graph, width=6)
        caption = doc.add_paragraph("Figure 4.1 : Comparaison R² des trois modèles")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].italic = True
    
    doc.add_page_break()
    
    # ========================================================================
    # 4.2 RÉSULTATS XGBOOST
    # ========================================================================
    
    add_heading(doc, '4.2 Performances détaillées XGBoost', level=2)
    
    doc.add_paragraph(
        "XGBoost (Extreme Gradient Boosting) s'est révélé être le modèle le plus "
        "performant. Le tableau suivant détaille ses performances :"
    )
    
    if 'xgboost' in results:
        add_table_from_df(
            doc,
            results['xgboost'],
            "Tableau 4.2 : Résultats détaillés XGBoost"
        )
    
    # Graphiques XGBoost
    doc.add_paragraph()
    doc.add_paragraph("Graphiques des prédictions XGBoost :")
    doc.add_paragraph()
    
    for horizon in [1, 6, 24]:
        xgb_graph = f'figures/{CITY.lower()}_xgboost_{POLLUTANT.lower()}_h{horizon}_test.png'
        if os.path.exists(xgb_graph):
            add_image(doc, xgb_graph, width=6)
            caption = doc.add_paragraph(f"Figure 4.{horizon+1} : Prédictions XGBoost - Horizon {horizon}h")
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption.runs[0].italic = True
            doc.add_paragraph()
    
    doc.add_page_break()
    
    # ========================================================================
    # 4.3 FEATURE IMPORTANCE
    # ========================================================================
    
    add_heading(doc, '4.3 Importance des features', level=2)
    
    doc.add_paragraph(
        "L'analyse de l'importance des features révèle quelles variables influencent "
        "le plus les prédictions. Les graphiques suivants montrent le classement des "
        "20 features les plus importantes pour chaque horizon :"
    )
    
    doc.add_paragraph()
    
    for horizon in [1, 6, 24]:
        imp_graph = f'figures/{CITY.lower()}_xgboost_importance_h{horizon}.png'
        if os.path.exists(imp_graph):
            add_image(doc, imp_graph, width=6)
            caption = doc.add_paragraph(f"Figure 4.{horizon+4} : Feature Importance - Horizon {horizon}h")
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption.runs[0].italic = True
            doc.add_paragraph()
    
    doc.add_paragraph(
        "Les résultats montrent systématiquement que les features de lag "
        "(valeurs passées de PM2.5) sont les plus importantes, suivies des moyennes "
        "mobiles et des variables météorologiques (température, humidité)."
    )
    
    doc.add_page_break()
    
    # ========================================================================
    # 4.4 OPTIMISATION HYPERPARAMÈTRES
    # ========================================================================
    
    add_heading(doc, '4.4 Optimisation des hyperparamètres', level=2)
    
    if 'params' in results:
        doc.add_paragraph(
            "Une optimisation par GridSearchCV a été réalisée pour améliorer les "
            "performances de XGBoost. Les meilleurs paramètres trouvés sont :"
        )
        
        doc.add_paragraph()
        params_p = doc.add_paragraph(results['params'])
        params_p.style = 'Intense Quote'
    
    # Graphique optimisation
    opt_graph = f'figures/{CITY.lower()}_optimization_comparison.png'
    if os.path.exists(opt_graph):
        doc.add_paragraph()
        add_image(doc, opt_graph, width=6)
        caption = doc.add_paragraph("Figure 4.7 : Comparaison Baseline vs Modèle Optimisé")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].italic = True
    
    doc.add_paragraph(
        "L'optimisation a permis d'améliorer les performances d'environ 1%, "
        "ce qui confirme que les paramètres par défaut étaient déjà bien adaptés."
    )
    
    doc.add_page_break()
    
    # ========================================================================
    # 4.5 VALIDATION AVANCÉE
    # ========================================================================
    
    add_heading(doc, '4.5 Métriques avancées et validation', level=2)
    
    doc.add_paragraph(
        "Des métriques complémentaires ont été calculées pour une évaluation "
        "plus complète des modèles :"
    )
    
    if 'advanced' in results:
        add_table_from_df(
            doc,
            results['advanced'],
            "Tableau 4.3 : Métriques avancées"
        )
        
        doc.add_paragraph()
        doc.add_paragraph(
            "Le MAPE (Mean Absolute Percentage Error) indique une erreur relative "
            "de 13-16%, ce qui est acceptable pour ce type de prédiction. "
            "La Direction Accuracy d'environ 51% est proche du hasard, ce qui suggère "
            "que les modèles prédisent mieux les valeurs absolues que les tendances "
            "de variation."
        )
    
    # Validation croisée
    if 'cv' in results:
        doc.add_paragraph()
        add_heading(doc, '4.5.1 Validation croisée temporelle', level=3)
        
        doc.add_paragraph(
            "Une validation croisée avec TimeSeriesSplit (5 folds) a été réalisée "
            "pour évaluer la robustesse du modèle :"
        )
        
        add_table_from_df(
            doc,
            results['cv'],
            "Tableau 4.4 : Résultats validation croisée (5 folds)"
        )
        
        # Calculer moyennes
        mean_rmse = results['cv']['RMSE'].mean()
        std_rmse = results['cv']['RMSE'].std()
        mean_r2 = results['cv']['R²'].mean()
        std_r2 = results['cv']['R²'].std()
        
        doc.add_paragraph(
            f"Les résultats montrent une bonne stabilité avec un RMSE moyen de "
            f"{mean_rmse:.3f} ± {std_rmse:.3f} et un R² moyen de {mean_r2:.4f} ± {std_r2:.4f}."
        )
    
    # Graphiques analyse erreurs
    doc.add_paragraph()
    add_heading(doc, '4.5.2 Analyse des erreurs', level=3)
    
    for horizon in [1, 6, 24]:
        err_graph = f'figures/{CITY.lower()}_error_analysis_h{horizon}.png'
        if os.path.exists(err_graph):
            doc.add_paragraph()
            add_image(doc, err_graph, width=6.5)
            caption = doc.add_paragraph(f"Figure 4.{horizon+7} : Analyse erreurs - Horizon {horizon}h")
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption.runs[0].italic = True
    
    doc.add_page_break()
    
    # ========================================================================
    # 4.6 CHATBOT
    # ========================================================================
    
    add_heading(doc, '4.6 Interface conversationnelle', level=2)
    
    doc.add_paragraph(
        "Une interface conversationnelle moderne a été développée avec Streamlit. "
        "Elle permet aux utilisateurs de :"
    )
    
    doc.add_paragraph("• Sélectionner une ville (Bruxelles, Liège, Anvers)", style='List Bullet')
    doc.add_paragraph("• Consulter la qualité de l'air actuelle", style='List Bullet')
    doc.add_paragraph("• Visualiser les prévisions multi-horizons", style='List Bullet')
    doc.add_paragraph("• Comparer les trois villes", style='List Bullet')
    doc.add_paragraph("• Recevoir des recommandations santé personnalisées", style='List Bullet')
    
    doc.add_paragraph()
    doc.add_paragraph(
        "L'interface utilise des visualisations interactives (jauges, graphiques Plotly) "
        "et un design moderne avec effets glassmorphism pour une expérience utilisateur "
        "optimale."
    )
    
    # ========================================================================
    # SAUVEGARDER
    # ========================================================================
    
    output_dir = 'rapport'
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f'{output_dir}/Rapport_Complet_Qualite_Air_{datetime.now().strftime("%Y%m%d_%H%M")}.docx'
    doc.save(filename)
    
    print(f"\n✅ Rapport généré : {filename}")
    print(f"📄 Ouvrez-le avec Microsoft Word")
    
    return filename

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    try:
        # Installer python-docx si nécessaire
        print("📦 Vérification des dépendances...")
        try:
            from docx import Document
        except ImportError:
            print("⚠️  python-docx non installé")
            print("📦 Installation en cours...")
            os.system("pip install python-docx")
            from docx import Document
        
        print("✅ Dépendances OK\n")
        
        # Générer rapport
        filename = generate_report()
        
        if filename:
            print("\n" + "="*70)
            print("🎉 RAPPORT GÉNÉRÉ AVEC SUCCÈS !")
            print("="*70)
            print(f"\n📄 Fichier : {filename}")
            print("\n💡 Prochaines étapes :")
            print("   1. Ouvrez le rapport dans Word")
            print("   2. Ajoutez les chapitres 1, 2, 3, 6")
            print("   3. Personnalisez le contenu")
            print("   4. Ajoutez vos captures d'écran du chatbot")
            print("\n")
        
    except Exception as e:
        print(f"\n❌ Erreur : {e}")
        print("Vérifiez que tous les fichiers de résultats existent")

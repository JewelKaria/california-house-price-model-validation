"""Builds Task3_Report.pdf (2-3 pages) from outputs/results.json and figures. Run the notebook first."""
import json
from pathlib import Path
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, ListFlowable, ListItem, KeepTogether

OUT = Path("outputs"); R = json.load(open(OUT / "results.json"))
NAVY = colors.HexColor("#1a365d")
ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=8.8, leading=11.6, spaceAfter=3)
cellp = ParagraphStyle("cp", parent=base, fontSize=7.6, leading=9, spaceAfter=0)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=11.2, leading=13.5, spaceBefore=6, spaceAfter=3, textColor=NAVY)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=NAVY, spaceAfter=1)
sub = ParagraphStyle("s", parent=base, fontSize=9.2, textColor=colors.HexColor("#4a5568"), spaceAfter=4)
cap = ParagraphStyle("c", parent=base, fontSize=7.6, leading=9.3, textColor=colors.HexColor("#4a5568"), alignment=1, spaceAfter=4)

def img(name, w):
    iw, ih = PI.open(OUT / name).size
    return Image(str(OUT / name), width=w * cm, height=w * cm * ih / iw)
def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, base), leftIndent=11) for i in items], bulletType="bullet", start="•", leftIndent=11, bulletFontSize=7)
def table(data, widths, bold=()):
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("FONTSIZE", (0, 0), (-1, -1), 7.6), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")]),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")), ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in bold: st.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(st)); return t
def pair(a, b, wa, wb):
    return Table([[img(a, wa), img(b, wb)]], colWidths=[(wa + 0.3) * cm, (wb + 0.3) * cm], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])

ov, cv, sp, tn, ft, nc, vc = R["overfit_table"], R["cv_table"], R["split_variability"], R["tuning_table"], R["final_table"], R["nested_cv"], R["validation_curve"]
fm, best = R["final_metrics"], R["best_model"]
by = {r["Model"]: r for r in ft}; b = ft[0]
lin, dt5 = by["Linear Regression (baseline)"], by["Decision Tree (max_depth=5)"]
dtt = by["Decision Tree (tuned)"]; unl = next(r for r in ov if r["Model"] == "Decision Tree (no limits)")
lc = R["learning_curve_end"]; nest = nc[best]
sdt = next(r for r in sp if "Decision Tree" in r["Model"]); slin = next(r for r in sp if "Linear" in r["Model"])
cvunl = next(r for r in cv if r["Model"] == "Decision Tree (no limits)"); cvd5 = next(r for r in cv if r["Model"] == "Decision Tree (max_depth=5)")
num = lambda v: (f"{v:.3g}" if isinstance(v, float) else str(v))
fmt = lambda d: ", ".join(f"{k} = {num(v)}" for k, v in d.items()) if isinstance(d, dict) else str(d)

S = [Paragraph("Model Validation, Overfitting Control &amp; Hyperparameter Tuning", title),
     Paragraph("AI &amp; ML Internship – Task 3 &nbsp;|&nbsp; California Housing dataset &nbsp;|&nbsp; Prepared by: Jewel Kariya", sub)]

S += [Paragraph("1. Objective and set-up", h1),
      Paragraph(f"Task 2 compared models; Task 3 checks whether the scores can be <b>trusted</b>: detect over- and underfitting, validate with cross-validation, tune hyper-parameters with "
                f"GridSearchCV and justify the final model. Data: {R['n_rows']:,} California block groups, target = median house value (units of $100,000), {R['n_train']:,} train / {R['n_test']:,} test rows. "
                "All tuning and cross-validation use the <b>training set only</b>; the test set is used once at the end. Scaling sits inside a scikit-learn Pipeline, so it is re-fitted inside every fold "
                "(scaling the whole dataset first, as in the brief, would leak validation data into training).", base)]

rows = [["Model", "Train RMSE", "Test RMSE", "Train R2", "Test R2", "Diagnosis"]]
for r in ov: rows.append([r["Model"], f"{r['Train RMSE']:.3f}", f"{r['Test RMSE']:.3f}", f"{r['Train R2']:.3f}", f"{r['Test R2']:.3f}", r["Diagnosis"]])
S += [Paragraph("2. Overfitting analysis", h1),
      table(rows, [5.2, 1.9, 1.9, 1.8, 1.8, 4.4]),
      Spacer(1, 3),
      Paragraph(f"The un-limited decision tree has a training RMSE of {unl['Train RMSE']:.3f} but a test RMSE of {unl['Test RMSE']:.3f}: it memorised the training data (<b>overfitting, high variance</b>). "
                f"Linear and Ridge Regression have similar train and test errors, but both are high (<b>underfitting, high bias</b>). "
                f"The validation curve shows the trade-off: as tree depth grows, training error falls to {vc['train_rmse_depth20']:.2f} while cross-validated error bottoms out at depth {vc['best_depth']} "
                f"({vc['cv_rmse_best']:.3f}) and then rises again ({vc['cv_rmse_depth20']:.3f} at depth 20).", base),
      img("fig_validation_curve.png", 10.5), Paragraph("Figure 1 – Validation curve (mean ± std over 5 folds): bias-variance trade-off.", cap)]

rows = [["Model", "Mean CV RMSE", "Std", "Mean CV R2", "Fold RMSEs"]]
for r in cv: rows.append([r["Model"], f"{r['Mean RMSE']:.3f}", f"{r['Std']:.3f}", f"{r['Mean R2']:.3f}", " / ".join(f"{r[f'Fold {i}']:.2f}" for i in range(1, 6))])
S += [Paragraph("3. Cross-validation results", h1),
      Paragraph("5-fold cross-validation on the training set: each fold is used once for validation. Mean and spread are reported.", base),
      table(rows, [5.2, 2.3, 1.5, 2.3, 5.5]), Spacer(1, 3),
      Paragraph(f"<b>Why one split is not enough:</b> repeating the same experiment on 30 random train/test splits, the depth-5 tree's test RMSE ranged from {sdt['min']:.3f} to {sdt['max']:.3f} "
                f"and Linear Regression's from {slin['min']:.3f} to {slin['max']:.3f}. On our single split the un-limited tree even looked better on the test set "
                f"(R<super>2</super> {unl['Test R2']:.2f} vs {by['Decision Tree (max_depth=5)']['Test R2']:.2f} for the depth-5 tree), but cross-validation correctly shows it is slightly worse "
                f"({cvunl['Mean RMSE']:.3f} vs {cvd5['Mean RMSE']:.3f}). Cross-validation averages out this luck.", base),
      pair("fig_cv_folds.png", "fig_split_variability.png", 8.4, 8.4),
      Paragraph("Figure 2 – RMSE of each CV fold (left) and test RMSE over 30 random splits (right).", cap)]

rows = [["Model", "Search space", "Best parameters", "CV RMSE"]]
for r in tn: rows.append([Paragraph(r["Model"], cellp), Paragraph(f"{r['Search space']} ({r['Combinations']} combos)", cellp), Paragraph(fmt(r["Best parameters"]), cellp), f"{r['Best CV RMSE']:.3f}"])
S += [Paragraph("4. Hyper-parameter tuning approach", h1),
      Paragraph("Each model was tuned with <b>GridSearchCV</b> (5-fold CV, scoring = RMSE, training data only). Decision Tree: first the grid from the brief, then a wider grid that adds "
                "<font face='Courier'>min_samples_leaf</font>. Ridge: 13 values of alpha. Gradient Boosting (an extra, stronger model): learning rate, number of trees and leaves per tree, "
                f"on the original features and on the Task 2 engineered features. Early stopping was also demonstrated: validation loss stops improving after about {R['early_stopping_iters']} trees.", base),
      table(rows, [4.4, 4.9, 6.1, 1.6]), Spacer(1, 3),
      pair("fig_grid_heatmap.png", "fig_early_stopping.png", 7.3, 9.4),
      Paragraph("Figure 3 – Decision-tree grid search heat-map (left); early stopping in Gradient Boosting (right).", cap)]

S += [Paragraph("5. Did tuning control the overfitting?", h1),
      Paragraph(f"Yes. For the decision tree, the gap between training and validation RMSE shrank from {lc['Decision Tree - no limits']['cv_rmse'] - lc['Decision Tree - no limits']['train_rmse']:.2f} (no limits) to "
                f"{lc['Decision Tree - tuned']['cv_rmse'] - lc['Decision Tree - tuned']['train_rmse']:.2f} (tuned), and the test RMSE improved from {unl['Test RMSE']:.3f} to {dtt['Test RMSE']:.3f}. "
                "Linear Regression's curves are high and close together (bias), which tuning cannot fix because more complexity, not less, is needed.", base),
      img("fig_learning_curves.png", 11.0), Paragraph("Figure 4 – Learning curves: training vs. cross-validated RMSE.", cap)]

rows = [["Model", "Stage", "CV RMSE", "Test RMSE", "Test MAE", "Test R2", "R2 gap"]]
for r in ft: rows.append([Paragraph(r["Model"], cellp), r["Stage"], f"{r['CV RMSE (mean)']:.3f} ± {r['CV RMSE (std)']:.3f}", f"{r['Test RMSE']:.3f}", f"{r['Test MAE']:.3f}", f"{r['Test R2']:.3f}", f"{r['Overfit gap (Train R2 - Test R2)']:.2f}"])
S += [KeepTogether([Paragraph("6. Model comparison (including Task 2 models)", h1),
      table(rows, [5.6, 2.5, 2.4, 1.6, 1.6, 1.4, 1.2], bold=(1,)),
      Paragraph("RMSE and MAE are in units of $100,000. Ranked by cross-validated RMSE; the selection was not based on the test set.", cap)])]

S += [Paragraph("7. Final model justification", h1),
      bullets([f"<b>Why this model:</b> {best} has the lowest cross-validated RMSE of all {len(ft)} candidates ({b['CV RMSE (mean)']:.3f} ± {b['CV RMSE (std)']:.3f}, versus {dtt['CV RMSE (mean)']:.3f} for the best tree and "
               f"{lin['CV RMSE (mean)']:.3f} for the linear models). The untouched test set confirms it: RMSE {fm['RMSE']:.3f}, R<super>2</super> {fm['R2']:.3f}, MAE {fm['MAE']:.3f} "
               f"(about ${fm['MAE']*1e5:,.0f}, versus ${lin['Test MAE']*1e5:,.0f} for the baseline; RMSE {(1 - fm['RMSE'] / lin['Test RMSE']) * 100:.0f}% lower).",
               f"<b>How overfitting was reduced:</b> limiting tree depth and leaf size (test RMSE {unl['Test RMSE']:.2f} to {dtt['Test RMSE']:.2f}); for boosting, a moderate learning rate, capped leaves and a tuned number of trees; "
               f"scaling inside the pipeline. The final train/test R<super>2</super> gap is only {b['Overfit gap (Train R2 - Test R2)']:.2f}.",
               f"<b>Why the cross-validation results can be trusted:</b> every row is validated once and the fold spread is small ({b['CV RMSE (std)']:.3f}); single splits vary much more; "
               f"<b>nested cross-validation</b> gives {nest['nested_cv_rmse']:.3f} ± {nest['nested_std']:.3f}, practically equal to the grid-search score {nest['plain_grid_cv_rmse']:.3f}, so tuning did not inflate the result; "
               f"and the test RMSE ({fm['RMSE']:.3f}) lies within one std of the CV estimate.",
               f"<b>Trade-offs:</b> Linear Regression is simplest and most interpretable but underfits (R<super>2</super> {lin['Test R2']:.2f}); the tuned tree is readable but only R<super>2</super> {dtt['Test R2']:.2f}; "
               f"Gradient Boosting is less interpretable and heavier (400 trees) but far more accurate (R<super>2</super> {fm['R2']:.2f}). If explainability were mandatory, the tuned tree or a linear model "
               "with engineered features would be the fallback.",
               "<b>Limitations:</b> the target is capped at $500k and the data is from 1990. The final model is saved with joblib (<font face='Courier'>outputs/best_model.joblib</font>)."])]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.6 * cm, 0.9 * cm, "AI & ML Internship – Task 3: Model Validation & Tuning"); c.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {d.page}"); c.restoreState()
doc = SimpleDocTemplate("Task3_Report.pdf", pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm, bottomMargin=1.5 * cm, title="Task 3 – Model Validation & Tuning")
doc.build(S, onFirstPage=footer, onLaterPages=footer); print("Report written")

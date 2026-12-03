"""Run with: py main.py. See README.md for setup and model assumptions."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from regression import (
    LinearRegressionGD,
    # RidgeRegression,
    regression_metrics,
    leave_one_out,
    # leave_one_out_ridge
)

ROOT = Path(__file__).resolve().parent
FEATURES = ['Assignments_1_to_5_pct', 'Quizzes_1_to_5_pct', 'Midterm_pct']

def load_grades(path):
    clean = pd.read_csv(path)

    expected_columns = [
        'Student_ID',
        'Assignments_1_to_5_pct',
        'Quizzes_1_to_5_pct',
        'Midterm_pct',
        'Final_exam_pct'
    ]

    if list(clean.columns) != expected_columns:
        raise ValueError('CSV does not have the expected prepared-grade format.')

    if clean.isna().any().any():
        raise ValueError('CSV contains missing values.')

    if not np.isfinite(clean[expected_columns].to_numpy()).all():
        raise ValueError('CSV contains invalid numeric values.')

    if ((clean[expected_columns[1:]] < 0) |
        (clean[expected_columns[1:]] > 100)).any().any():
        raise ValueError('Grades must be between 0 and 100.')

    if len(clean) < 6:
        raise ValueError('At least six complete records are needed.')

    return clean, {
        'students': len(clean),
        'metadata_rows_removed': 0,
        'selected_source_columns': expected_columns[1:],
        'target_column': 'Final_exam_pct',
        'source_file': str(path.name)
    }

def make_plots(clean, predictions, rows, full_model, out):
    plt.rcParams.update({'font.size':11})
    y=clean.Final_exam_pct.to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(12,5))

    for ax,name in zip(axes,['Midterm only','Multiple regression']):
        pred=predictions[name].to_numpy()
        low=min(0,float(pred.min()),float(y.min())); high=max(100,float(pred.max()),float(y.max()))
        ax.scatter(y,pred,color='#257ba0',s=55,edgecolors='white')
        ax.plot([low,high],[low,high],'--',color='#c57437',label='Perfect prediction')
        ax.set(xlabel='Actual final exam (%)',ylabel='Predicted final exam (%)',title=name,xlim=(low,high),ylim=(low,high))
        ax.legend()

    fig.suptitle('Leave-one-out predictions: each student excluded from training')
    fig.tight_layout();fig.savefig(out/'actual_vs_predicted.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(rows))
    ax.bar(x-.18,[r['MAE'] for r in rows],.36,label='MAE',color='#257ba0')
    ax.bar(x+.18,[r['RMSE'] for r in rows],.36,label='RMSE',color='#c57437')
    ax.set_xticks(x,[r['Model'] for r in rows]);ax.set(ylabel='Percentage points (lower is better)',title='Prediction error on held-out students');ax.legend()
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));pred=predictions['Multiple regression'].to_numpy()
    ax.scatter(pred,y-pred,color='#257ba0');ax.axhline(0,color='#c57437',linestyle='--')
    ax.set(xlabel='Predicted final exam (%)',ylabel='Actual minus predicted (percentage points)',title='Multiple regression: held-out residuals')
    fig.tight_layout();fig.savefig(out/'residuals.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(full_model.loss_history_,color='#257ba0')
    ax.set(xlabel='Gradient descent iteration',ylabel='Training mean squared error',title='Full-data fit: optimization, not test performance')
    fig.tight_layout();fig.savefig(out/'training_loss.png',dpi=170);plt.close(fig)

def run(csv_path, out, demo=None, new_student=None):
    out.mkdir(parents=True,exist_ok=True)
    clean,info=load_grades(csv_path)
    X=clean[FEATURES].to_numpy();y=clean.Final_exam_pct.to_numpy()
    clean.to_csv(out/'prepared_grades.csv',index=False)
    predictions=pd.DataFrame({'Student_ID':clean.Student_ID,'Actual_final_exam_pct':y})
    diagnostics={}; rows=[]

    models = [
        ('Midterm only', [2]),
        ('Assignments + midterm', [0, 2]),
        ('Quizzes + midterm', [1, 2]),
        ('Assignments + quizzes', [0, 1]),
        ('Multiple regression', [0, 1, 2])
    ]

    '''
# Test Ridge regression with different regularization strengths.
    ridge_alphas = [0.1, 1.0, 10.0, 20.0, 50.0]

    for name, features in models:
        for alpha in ridge_alphas:
            ridge_name = f'Ridge alpha={alpha}: {name}'

            pred, baseline, diag = leave_one_out_ridge(
                X[:, features], y, alpha=alpha
            )

            predictions[ridge_name] = pred
            diagnostics[ridge_name] = diag

            rows.append({
                'Model': ridge_name,
                **regression_metrics(y, pred)
            })
    '''

    for name, features in models:
        pred, baseline, diag = leave_one_out(X[:, features], y)
        predictions[name] = pred
        diagnostics[name] = diag
        rows.append({
            'Model': name,
            **regression_metrics(y, pred)
        })

    predictions['Training-mean baseline']=baseline
    rows.insert(0,{'Model':'Training-mean baseline',**regression_metrics(y,baseline)})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    predictions.to_csv(out/'predictions.csv',index=False)
    full_model=LinearRegressionGD().fit(X,y)

    summary={'data':info,'evaluation':f'Leave-one-out cross-validation; {len(clean)-1} training rows per fold for supplied {len(clean)}-student file',
        'features':FEATURES,'metrics':rows,'fold_diagnostics':diagnostics,
        'full_data_model':{'intercept':full_model.intercept_,'coefficients':full_model.coef_.tolist(),
            'iterations':full_model.iterations_,'converged':full_model.converged_},
        'settings':{'learning_rate':0.05,'max_iterations':30000,'gradient_tolerance':1e-8},
        'timing_assumption':'Selected input grades available before final exam; confirm with instructor.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    
    make_plots(clean,predictions,rows,full_model,out)
    print(f'Loaded {len(clean)} students from {csv_path.name}.')
    print('Target: FINAL EXAM percentage (not overall course grade).')
    print(f'Evaluation: leave one student out, train on the other {len(clean)-1}, repeat for every student.\n')
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda v:f'{v:.3f}'))
    print('\nMAE/RMSE: percentage-point errors; smaller is better. R2: higher is better; negative is possible.')
    print('Full-data equation (for future predictions, NOT the cross-validation score):')
    print(f'Final exam % = {full_model.intercept_:.4f}'+''.join(f' {v:+.4f} * {name}' for v,name in zip(full_model.coef_,FEATURES)))

    if (
        not full_model.converged_
        or any(
            'converged' in d and not d['converged']
            for group in diagnostics.values()
            for d in group
        )
    ):
        print('WARNING: at least one gradient-descent fit reached the iteration limit.')

    if demo is not None:
        if not 1 <= demo <= len(clean):raise ValueError(f'--demo must be between 1 and {len(clean)}.')
        print('\nHELD-OUT STUDENT DEMO (row-based ID, not an identity):')
        print(clean.iloc[demo-1].to_string());print(predictions.iloc[demo-1].to_string())

    if new_student is not None:
        if not np.isfinite(new_student).all() or min(new_student)<0:
            raise ValueError('Enter three finite, nonnegative percentages.')
        value=float(full_model.predict([new_student])[0])
        print(f'\nNew example: predicted final exam = {value:.2f}%.')
        if value<0 or value>100: print('Prediction is outside 0-100%; linear regression is unbounded. No clipping applied.')
        if np.any(np.array(new_student)<X.min(axis=0)) or np.any(np.array(new_student)>X.max(axis=0)):
            print('At least one input is outside the observed training range (extrapolation).')
    print(f'\nGraphs and tables saved to: {out.resolve()}')
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--both', action='store_true',
                        help='Run both CSC310 and CSC142')

    parser.add_argument('--csv', default='data/CSC310_prepared_grades.csv')
    parser.add_argument('--out', default='results/CSC310')

    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--predict', nargs=3, type=float)

    args = parser.parse_args()

    if args.both:
        print('\n========== CSC310 ==========')
        run(
            ROOT / 'data/CSC310_prepared_grades.csv',
            ROOT / 'results/CSC310',
            None,
            None
        )

        print('\n========== CSC142 ==========')
        run(
            ROOT / 'data/CSC142_prepared_grades.csv',
            ROOT / 'results/CSC142',
            None,
            None
        )

    else:
        run(
            ROOT / args.csv,
            ROOT / args.out,
            args.demo,
            args.predict
        )

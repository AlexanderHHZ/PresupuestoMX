"""Reproduce the dataset processing and training from the original official CSV."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent
UMBRAL = 0.80
MONTOS = ["monto_aprobado", "monto_modificado", "monto_aprobado_mensual",
          "monto_modificado_mensual", "monto_pagado"]
CATEGORIAS = ["desc_ramo", "desc_gpo_funcional", "desc_funcion", "desc_capitulo",
              "desc_tipogasto", "desc_ff", "entidad_federativa", "id_modalidad",
              "id_partida_especifica", "id_pp", "id_ur"]
NUMERICAS = MONTOS[:4] + ["variacion", "cambio_periodo"]
FEATURES = NUMERICAS + CATEGORIAS
DATA_COLS = list(dict.fromkeys(["ciclo", "id_ramo", "id_entidad_federativa",
    "desc_ramo", "id_ur", "desc_ur", "desc_gpo_funcional", "desc_funcion", "id_modalidad",
    "id_pp", "desc_pp", "desc_capitulo", "id_partida_especifica", "desc_partida_especifica",
    "desc_tipogasto", "desc_ff", "entidad_federativa", "tipo_gasto"] + MONTOS))

def preparar_x(df):
    """Only context and plan variables. Paid amount is intentionally excluded."""
    d = df.copy()
    for c in CATEGORIAS:
        d[c] = d[c].astype(str)
    d["variacion"] = np.sign(d.monto_modificado-d.monto_aprobado)*np.log1p(abs(d.monto_modificado-d.monto_aprobado))
    d["cambio_periodo"] = np.sign(d.monto_modificado_mensual-d.monto_aprobado_mensual)*np.log1p(abs(d.monto_modificado_mensual-d.monto_aprobado_mensual))
    return d[FEATURES]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="PEF_avance_gasto.csv", help="Ruta al CSV fuente sin modificar")
    args=parser.parse_args()
    source=Path(args.csv)
    df=pd.read_csv(source, low_memory=False, dtype={"id_ur":str,"id_modalidad":str})
    missing=set(DATA_COLS)-set(df)
    if missing: raise ValueError(f"Columnas faltantes: {missing}")
    calidad={"filas_originales":len(df),"columnas_originales":len(df.columns),
             "nulos_originales":int(df.isna().sum().sum()),"duplicados_exactos":int(df.duplicated().sum()),
             "ciclos":sorted(df.ciclo.dropna().astype(int).unique().tolist()),
             "archivo":source.name,"bytes":source.stat().st_size,
             "sha256":hashlib.file_digest(source.open("rb"),"sha256").hexdigest()}
    d=df.drop_duplicates().loc[:,DATA_COLS].copy()
    del df
    for c in MONTOS:d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=DATA_COLS).reset_index(drop=True)
    d.insert(0,"registro", np.arange(1,len(d)+1))
    d["elegible"]=(d.monto_modificado_mensual>0)&(d.monto_pagado>=0)
    d["rezago_observado"]=np.where(d.elegible,(d.monto_pagado<UMBRAL*d.monto_modificado_mensual).astype(int),-1)
    p=d[d.elegible].copy().reset_index(drop=True)
    X=preparar_x(p);y=p.rezago_observado.astype(int)
    groups=p.entidad_federativa
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    cat=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,max_categories=240)
    pre=ColumnTransformer([("num","passthrough",NUMERICAS),("cat",cat,CATEGORIAS)],verbose_feature_names_out=False)
    clf=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=40,learning_rate=.12,
         categorical_features=list(range(len(NUMERICAS),len(FEATURES))),random_state=42)
    modelo=make_pipeline(pre,clf)
    modelo.fit(X.iloc[a],y.iloc[a])
    yp=modelo.predict(X.iloc[b]);pr=modelo.predict_proba(X.iloc[b])[:,1]
    reporte=classification_report(y.iloc[b],yp,output_dict=True,zero_division=0)
    met={"modelo":"HistGradientBoostingClassifier","version_sklearn":sklearn.__version__,
         "umbral_rezago":UMBRAL,"semilla":42,"filas_procesadas":len(d),
         "filas_elegibles":len(p),"filas_excluidas_ml":len(d)-len(p),
         "filas_rezago_observado":int(y.sum()),"proporcion_rezago":float(y.mean()),
         "n_train":len(a),"n_test":len(b),"entidades_test":sorted(groups.iloc[b].unique().tolist()),
         "entidades_train":sorted(groups.iloc[a].unique().tolist()),
         "accuracy":float(accuracy_score(y.iloc[b],yp)),
         "balanced_accuracy":float(balanced_accuracy_score(y.iloc[b],yp)),
         "roc_auc":float(roc_auc_score(y.iloc[b],pr)),
         "baseline_accuracy":float((y.iloc[b]==int(y.iloc[a].mean()>=.5)).mean()),
         "reporte":reporte,"matriz_confusion":confusion_matrix(y.iloc[b],yp).tolist(),
         "variables":FEATURES,"calidad":calidad}
    (ROOT/"data").mkdir(exist_ok=True);(ROOT/"modelos").mkdir(exist_ok=True)
    # Include all clean rows (including accounting adjustments) for dashboard totals.
    d.to_csv(ROOT/"data"/"presupuesto.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    joblib.dump(modelo,ROOT/"modelos"/"modelo_presupuesto.pkl",compress=3)
    (ROOT/"modelos"/"metricas.json").write_text(json.dumps(met,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Accuracy: {met['accuracy']:.2%} | Balanceada: {met['balanced_accuracy']:.2%} | ROC-AUC: {met['roc_auc']:.3f}")
    print(f"Entrenamiento: {len(a):,} | Prueba: {len(b):,} | Elegibles: {len(p):,}")
    print("Matriz de confusión:",met["matriz_confusion"])
    print("Modelo y datos optimizados guardados.")
if __name__=="__main__": main()

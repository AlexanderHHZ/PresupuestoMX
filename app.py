"""Presupuesto Inteligente MX — Streamlit dashboard."""
import html
import json
import os
from pathlib import Path

# Restrict threaded numerical work on small cloud CPU quotas.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analisis import FUENTE, indicador, resumir, predecir, generar_groq, local_recommendation
from entrenar import MONTOS, UMBRAL, CATEGORIAS

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Presupuesto Inteligente MX",page_icon="📊",layout="wide",initial_sidebar_state="expanded")
st.markdown("<style>"+(ROOT/"assets"/"portal.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)

# Original geometric civic identity; not an official emblem.
MARK = """<svg viewBox="0 0 40 40" fill="none" aria-hidden="true"><path d="M5 13L20 5L35 13H5Z" fill="#E8D2A8"/><path d="M8 16H32M6 34H34" stroke="#fff" stroke-width="2.7" stroke-linecap="round"/><rect x="9" y="20" width="5" height="11" rx="1" fill="#fff"/><rect x="17.5" y="17" width="5" height="14" rx="1" fill="#fff"/><rect x="26" y="23" width="5" height="8" rx="1" fill="#fff"/></svg>"""
HERO_ART = """<svg viewBox="0 0 270 242" xmlns="http://www.w3.org/2000/svg" fill="none" aria-hidden="true">
<g stroke="#EFD4A2" stroke-width="1.15" opacity=".65">
<path d="M7 212h255M18 200h233M26 187h217M30 78L135 25l105 53zM35 90h200M42 98h186M44 179h182M34 186h202"/>
<rect x="58" y="102" width="22" height="75" rx="1"/><rect x="97" y="102" width="22" height="75" rx="1"/>
<rect x="151" y="102" width="22" height="75" rx="1"/><rect x="190" y="102" width="22" height="75" rx="1"/>
<path d="M126 177v-45a9 9 0 1 1 18 0v45M135 33v30M107 63h56M69 108v63M108 108v63M162 108v63M201 108v63"/>
<circle cx="135" cy="68" r="11"/><circle cx="135" cy="68" r="4"/>
<path d="M25 225h220M11 238h248"/>
</g><g fill="#F3D7A2" opacity=".47"><circle cx="50" cy="52" r="3"/><circle cx="220" cy="47" r="3"/><circle cx="135" cy="11" r="3"/></g></svg>"""


@st.cache_resource(show_spinner="Cargando los datos del presupuesto…")
def cargar_datos():
    # Shared read-only source; every derived table is built separately.
    return pd.read_csv(ROOT/"data"/"presupuesto.csv.gz",dtype={"id_ur":str,"id_modalidad":str})
@st.cache_resource
def cargar_modelo():
    return joblib.load(ROOT/"modelos"/"modelo_presupuesto.pkl")
@st.cache_data
def cargar_metricas():
    return json.loads((ROOT/"modelos"/"metricas.json").read_text(encoding="utf-8"))

d=cargar_datos();m=cargar_metricas()
MINT="#216B58";BLUE="#842D46";GOLD="#B17C30";RED="#A8304C";TEXT="#304D41";MUTED="#6B7E72"
def money(n, compact=True):
    n=float(n)
    if not compact:return f"${n:,.2f}"
    for scale, suffix in [(1e12,"B"),(1e9," mil M"),(1e6," M"),(1e3," mil")]:
        if abs(n)>=scale:return f"${n/scale:,.2f}{suffix}"
    return f"${n:,.0f}"
def pct(x):
    return "N/D" if x is None or not np.isfinite(x) else f"{x:.1%}"
def hero(kicker,title,desc):
    st.markdown(f'<div class="hero"><div class="hero-copy"><div class="eyebrow">{html.escape(kicker)}</div><h1>{html.escape(title)}</h1><p>{html.escape(desc)}</p><div class="hero-sub">TRANSPARENCIA &nbsp;•&nbsp; PARTICIPACIÓN &nbsp;•&nbsp; DECISIONES INFORMADAS</div></div><div class="hero-art">{HERO_ART}</div></div>',unsafe_allow_html=True)
def note(s):
    st.markdown(f'<div class="statnote">{html.escape(s)}</div>',unsafe_allow_html=True)
def style(fig,height=360):
    fig.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TEXT,size=12,family="Arial, sans-serif"),margin=dict(l=8,r=16,t=27,b=12),height=height,
                      legend=dict(orientation="h",y=1.13,x=0,font=dict(size=11)),hoverlabel=dict(bgcolor="#FFFFFF",font_color="#273A34",bordercolor="#D4DED5"))
    fig.update_xaxes(gridcolor="#E6EBE5",zerolinecolor="#CED9D0",automargin=True)
    fig.update_yaxes(gridcolor="#E6EBE5",zerolinecolor="#CED9D0",automargin=True)
    return fig
def truncate_label(x, limit=41):
    text=str(x)
    return text if len(text)<=limit else text[:limit-1]+"…"
def navigate(page):
    st.session_state["nav"]=page
def heading(title,detail):
    st.markdown(f'<div class="filter-heading"><strong>{html.escape(title)}</strong><small>{html.escape(detail)}</small></div>',unsafe_allow_html=True)
def civic_card(num,title,description,green=False):
    st.markdown(f'<div class="civic-card {"green" if green else ""}"><span class="civic-number">{num}</span><strong>{html.escape(title)}</strong><p>{html.escape(description)}</p></div>',unsafe_allow_html=True)
def bar_compare(summary,group,limit=10):
    q=summary.nlargest(limit,"programado").sort_values("programado")
    fig=go.Figure()
    for col,name,color in [("programado","Previsto para pagar",BLUE),("pagado","Pagado",MINT)]:
        fig.add_bar(y=q[group],customdata=q[group],x=q[col]/1e6,name=name,orientation="h",marker_color=color,
                    hovertemplate="%{customdata}<br>%{x:,.2f} millones<extra>"+name+"</extra>")
    fig.update_layout(barmode="group",bargap=.33,bargroupgap=.12,xaxis_title="Millones · importes del registro oficial")
    fig.update_yaxes(tickmode="array",tickvals=q[group].tolist(),ticktext=q[group].map(truncate_label).tolist())
    return style(fig,405)
def api_key():
    try:return st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    except Exception:return os.getenv("GROQ_API_KEY")
INICIO="¿En qué se gasta el dinero?"
EXPLORAR="Consulta tu estado"
RADAR="Revisar con IA"
METODO="Cómo funciona"
PAGES=[INICIO,EXPLORAR,RADAR,METODO]
def kpis(x):
    s=indicador(x)
    c=st.columns(4)
    c[0].metric("Dinero previsto para pagar",money(s["programado"]),help="Monto actualizado que se tenía previsto pagar en el periodo. Total exacto: "+money(s["programado"],False))
    c[1].metric("Dinero pagado",money(s["pagado"]),help="Pagos registrados en la fuente oficial. Total exacto: "+money(s["pagado"],False))
    c[2].metric("Diferencia de pago",money(s["brecha"]),help="Dinero previsto menos dinero pagado. No necesariamente es deuda o dinero perdido.")
    c[3].metric("Porcentaje pagado",pct(s["avance"]),help="Pago registrado dividido por el dinero previsto, cuando este es positivo.")
    return s

def estado_pago(s):
    """An accessible explanation without interpreting accounting differences as debts."""
    av=s["avance"]
    if av is None:
        return "No hay un monto previsto positivo para calcular el porcentaje pagado."
    if 0<=av<=1:
        return f"De cada 100 unidades previstas para pagar, se registraron {av*100:,.1f} pagadas. La diferencia merece contexto: puede deberse al calendario, ajustes u otros motivos."
    return f"El pago equivale al {av*100:,.1f}% de lo previsto. Los ajustes contables pueden dar porcentajes negativos o superiores al 100%."

def render_ai(report,prefix,default_audience="Ciudadanía"):
    """Show on-demand Groq output and a clearly identified local alternative."""
    with st.container(border=True):
        st.markdown('<div class="ai-kicker">✦ ASISTENTE INTELIGENTE</div>',unsafe_allow_html=True)
        st.subheader("Entiende estas cifras con IA" if report.get("tipo")=="resumen" else "¿Qué significa este resultado?")
        st.caption("Elige para quién quieres la explicación. La IA utiliza las cifras que estás viendo.")
        aud=st.radio("Tipo de explicación",["Ciudadanía","Funcionarios públicos"],
                     index=0 if default_audience=="Ciudadanía" else 1,horizontal=True,key=prefix+"_aud")
        sig=json.dumps({"datos":report,"audiencia":aud},ensure_ascii=False,sort_keys=True,allow_nan=False)
        sigkey=prefix+"_sig";outkey=prefix+"_out"
        if st.session_state.get(sigkey)!=sig:
            st.session_state.pop(outkey,None)
            st.session_state[sigkey]=sig
        label="Explicarme estas cifras con IA" if report.get("tipo")=="resumen" else "Generar recomendaciones con IA"
        if st.button(label,type="primary",key=prefix+"_generate",width="stretch"):
            key=api_key()
            if not key:
                st.warning("El asistente no está conectado. Configura GROQ_API_KEY para generar la explicación.")
            else:
                with st.spinner("Preparando una explicación de tus datos…"):
                    try:
                        st.session_state[outkey]=generar_groq(key,report,aud)
                    except Exception:
                        st.warning("No se pudo conectar con el asistente de IA. Intenta nuevamente más tarde.")
        if outkey in st.session_state:
            msg,model_id=st.session_state[outkey]
            st.success("Explicación generada por inteligencia artificial")
            st.markdown(msg)
            st.caption(f"Modelo de Groq: {model_id}")
            st.download_button("Descargar informe",msg,"informe_presupuesto.md","text/markdown",key=prefix+"_download")
        else:
            with st.expander("Ver orientación rápida sin IA",expanded=False):
                st.markdown(local_recommendation(report,aud))
                st.caption("Guía de consulta automática basada en reglas.")

def resumen_report(s,estado,funcion,ramo,prioridades):
    top=prioridades[prioridades["brecha"]>0].head(3)
    return {"tipo":"resumen","ciclo":2026,"fecha_del_periodo":"no disponible",
            "filtros":{"estado":estado,"area":funcion,"institucion":ramo},
            "cifras":s,
            "instituciones_con_mayor_diferencia_positiva":[
                {"institucion":str(r.desc_ramo),"previsto":float(r.programado),"pagado":float(r.pagado),"diferencia":float(r.brecha)}
                for r in top.itertuples(index=False)]}

def show_compare(summary,group):
    st.plotly_chart(bar_compare(summary,group),width="stretch",theme=None,config={"displaylogo":False})

def tabla_resumen(summary,group,label):
    cols=[group,"programado","pagado","brecha","avance","registros","alertas"]
    nombres={group:label,"programado":"Dinero previsto","pagado":"Dinero pagado",
             "brecha":"Diferencia","avance":"% pagado","registros":"Registros","alertas":"Pagos inferiores al 80%"}
    tab=summary[cols].rename(columns=nombres)
    st.dataframe(tab,hide_index=True,width="stretch",column_config={
        name:st.column_config.NumberColumn(format="%.2f") for name in ["Dinero previsto","Dinero pagado","Diferencia","% pagado"]})
    st.download_button("Descargar resumen CSV",tab.to_csv(index=False).encode("utf-8-sig"),"resumen_presupuesto.csv","text/csv",key="desc_resumen")

with st.sidebar:
    st.markdown(f'<div class="brand"><div class="brandmark">{MARK}</div><div><strong>Presupuesto<br>Inteligente MX</strong><small>Observatorio ciudadano</small></div></div>',unsafe_allow_html=True)
    st.markdown('<div class="side-kicker">¿Qué quieres consultar?</div>',unsafe_allow_html=True)
    page=st.radio("Navegación",PAGES,label_visibility="collapsed",key="nav")
    st.divider()
    st.markdown('<div class="side-kicker">Presupuesto público · 2026</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="sidebar-records"><small>Registros disponibles</small><strong>{len(d):,}</strong><small>Fuente: SHCP / datos.gob.mx</small></div>',unsafe_allow_html=True)
    st.link_button("Consultar fuente oficial ↗",FUENTE)
    st.divider()
    st.caption("Asistente de IA: "+("clave configurada" if api_key() else "sin conexión · consulta disponible"))
    st.caption("Observatorio independiente")

st.markdown('<div class="public-bar"><div class="public-bar-title">PRESUPUESTO ABIERTO &nbsp;/&nbsp; MÉXICO 2026</div><div class="public-badge">Información para todos</div></div>',unsafe_allow_html=True)

if page in (INICIO,EXPLORAR):
    hero("GASTO PÚBLICO · DATOS 2026",
         "¿A dónde va nuestro dinero?" if page==INICIO else "Conoce el gasto en tu estado",
         "Consulta cuánto dinero se tenía previsto pagar, cuánto se pagó y qué conviene revisar. Descubre el presupuesto sin necesidad de ser especialista."
         if page==INICIO else "Elige un estado y un área de interés. Encuentra información de salud, educación, infraestructura y otras funciones del gobierno.")
    with st.container(border=True):
        heading("Elige qué quieres consultar","Los datos cambian con tus filtros")
        a,b,c=st.columns(3)
        with a:
            estado=st.selectbox("Estado o ubicación",["Todas"]+sorted(d.entidad_federativa.unique()),key="f_estado")
        dd=d if estado=="Todas" else d[d.entidad_federativa==estado]
        with b:
            funcion=st.selectbox("Área de gasto",["Todos"]+sorted(dd.desc_gpo_funcional.unique()),key="f_func",
                                 help="Finalidad general del gasto, por ejemplo desarrollo social.")
        dd=dd if funcion=="Todos" else dd[dd.desc_gpo_funcional==funcion]
        with c:
            ramo=st.selectbox("Institución",["Todos"]+sorted(dd.desc_ramo.unique()),key="f_ramo",
                             help="Dependencia o institución registrada en el presupuesto federal.")
        x=dd if ramo=="Todos" else dd[dd.desc_ramo==ramo]
    if x.empty:
        st.warning("No hay registros con esos filtros. Elige otra combinación.");st.stop()
    heading("El dinero público en cuatro cifras",f"{len(x):,} registros del presupuesto federal")
    s=kpis(x)
    note(estado_pago(s))
    st.caption("Importes de la fuente oficial. M = millones; mil M = miles de millones; B = billones. El archivo no especifica la unidad monetaria ni la fecha exacta de corte.")
    prioridades=resumir(x,"desc_ramo").sort_values("brecha",ascending=False)
    render_ai(resumen_report(s,estado,funcion,ramo,prioridades),"inicio_ai" if page==INICIO else "explorar_ai")
    if page==INICIO:
        left,right=st.columns([1.55,1])
        with left:
            with st.container(border=True):
                st.subheader("¿Cuánto se tenía previsto pagar y cuánto se pagó?")
                group="entidad_federativa" if estado=="Todas" else "desc_ramo"
                show_compare(resumir(x,group),group)
                st.caption("Los 10 grupos con más dinero previsto en esta consulta.")
        with right:
            with st.container(border=True):
                st.subheader("¿Qué pagos conviene revisar?")
                nr=s["rezagos"];ok=s["elegibles"]-nr;other=s["registros"]-s["elegibles"]
                fig=go.Figure(go.Pie(labels=["Menos del 80% pagado","80% o más pagado","Sin comparación"],values=[nr,ok,other],
                    hole=.74,marker=dict(colors=[GOLD,MINT,"#D0D8D0"],line=dict(color="#FFFFFF",width=2)),textinfo="percent",sort=False))
                fig.add_annotation(text=f"<b>{nr:,}</b><br><span style='font-size:12px'>por revisar</span>",showarrow=False,font=dict(size=21,color=TEXT))
                st.plotly_chart(style(fig,310),width="stretch",theme=None,config={"displaylogo":False})
                st.caption("Se muestran registros, no personas ni faltas comprobadas. Un pago menor al 80% es una señal de revisión.")
        with st.container(border=True):
            st.subheader("Instituciones con mayor diferencia de pago")
            q=prioridades.head(10)
            fig=go.Figure(go.Bar(x=q.brecha/1e6,y=q.desc_ramo,customdata=q.desc_ramo,orientation="h",
                marker_color=[GOLD if v>0 else MINT for v in q.brecha],hovertemplate="%{customdata}<br>Diferencia: %{x:,.2f} millones<extra></extra>"))
            fig.update_yaxes(autorange="reversed",tickmode="array",tickvals=q.desc_ramo.tolist(),ticktext=q.desc_ramo.map(truncate_label).tolist())
            fig.update_layout(xaxis_title="Dinero previsto menos dinero pagado · millones")
            st.plotly_chart(style(fig,400),width="stretch",theme=None,config={"displaylogo":False})
            st.caption("Una diferencia positiva invita a revisar el calendario y los pagos. No demuestra que el dinero se haya perdido.")
        st.subheader("¿Qué puedes hacer con esta información?")
        a,b=st.columns(2)
        with a:
            civic_card("01","Soy ciudadano","Busca qué institución atiende el servicio que te interesa, compara pagos y descarga información.")
            st.button("Consultar mi estado",key="go_explorer",on_click=navigate,args=(EXPLORAR,),width="stretch")
        with b:
            civic_card("02","Trabajo en una institución","Identifica conceptos de gasto que requieren revisión y obtén recomendaciones para dar seguimiento.",True)
            st.button("Revisar pagos con IA",key="go_radar",on_click=navigate,args=(RADAR,),width="stretch")
    else:
        st.subheader("Compara el gasto")
        gr_label=st.radio("Mostrar resultados por",["Estado","Institución","Programa","Tipo de servicio"],horizontal=True)
        group={"Estado":"entidad_federativa","Institución":"desc_ramo","Programa":"desc_pp","Tipo de servicio":"desc_funcion"}[gr_label]
        summary=resumir(x,group).sort_values("brecha",ascending=False)
        show_compare(summary,group)
        tabla_resumen(summary,group,gr_label)
        st.divider()
        st.subheader("Busca el destino del dinero")
        texto=st.text_input("Buscar por servicio, programa o concepto",placeholder="Ej. salud, medicamentos, educación…")
        tipo=st.radio("Mostrar",["Todos","Pagos inferiores al 80%","Pagos del 80% o más","Sin comparación"],horizontal=True)
        if texto.strip():
            t=texto.strip()
            x=x[x.desc_pp.str.contains(t,case=False,regex=False)|x.desc_partida_especifica.str.contains(t,case=False,regex=False)]
        if tipo!="Todos":
            x=x[x.rezago_observado=={"Pagos inferiores al 80%":1,"Pagos del 80% o más":0,"Sin comparación":-1}[tipo]]
        cols=["registro","entidad_federativa","desc_ramo","desc_pp","desc_partida_especifica","monto_modificado_mensual","monto_pagado","rezago_observado"]
        det=x[cols].copy()
        det["Diferencia"]=det.monto_modificado_mensual-det.monto_pagado
        det["Estado del pago"]=det.rezago_observado.map({1:"Menos del 80%",0:"80% o más",-1:"Sin comparación"})
        det=det.drop(columns="rezago_observado").sort_values("Diferencia",ascending=False).rename(columns={
            "registro":"Registro","entidad_federativa":"Estado","desc_ramo":"Institución","desc_pp":"Programa",
            "desc_partida_especifica":"Concepto del gasto","monto_modificado_mensual":"Dinero previsto","monto_pagado":"Dinero pagado"})
        st.caption(f"{len(det):,} resultados · hasta 1,000 en pantalla")
        st.dataframe(det.head(1000),hide_index=True,width="stretch",column_config={
            k:st.column_config.NumberColumn(format="%.2f") for k in ["Dinero previsto","Dinero pagado","Diferencia"]})
        if st.checkbox("Preparar descarga de todos los resultados",key="full_csv"):
            st.download_button("Descargar resultados CSV",det.to_csv(index=False).encode("utf-8-sig"),"detalle_presupuesto.csv","text/csv")
        st.button("Revisar un concepto con IA",on_click=navigate,args=(RADAR,),key="explorer_to_radar",width="stretch")

elif page==RADAR:
    hero("INTELIGENCIA ARTIFICIAL · SEGUIMIENTO DE PAGOS","Encuentra qué merece atención",
         "Selecciona un concepto real del presupuesto. Compara el dinero previsto con lo pagado y recibe una señal de revisión y recomendaciones con inteligencia artificial.")
    eligible=d[d.elegible] 
    with st.container(border=True):
        heading("1. Elige qué dinero quieres revisar","Selecciona un registro real")
        a,b=st.columns(2)
        with a:
            entidades=sorted(eligible.entidad_federativa.unique())
            estado=st.selectbox("Estado",entidades,index=entidades.index("Sinaloa") if "Sinaloa" in entidades else 0,key="rad_estado")
        frame=eligible[eligible.entidad_federativa==estado]
        with b:
            ramos=sorted(frame.desc_ramo.unique())
            ramo=st.selectbox("Institución",ramos,index=ramos.index("Instituto Mexicano del Seguro Social") if "Instituto Mexicano del Seguro Social" in ramos else 0,key="rad_ramo")
        frame=frame[frame.desc_ramo==ramo]
        programas=sorted(frame.desc_pp.unique())
        prog=st.selectbox("Programa o servicio público",programas,index=programas.index("Servicios de atención a la salud") if "Servicios de atención a la salud" in programas else 0,key="rad_prog")
        frame=frame[frame.desc_pp==prog].sort_values("monto_modificado_mensual",ascending=False)
        ids=frame.set_index("registro")
        selected=st.selectbox("¿En qué se usa el dinero?",ids.index.tolist(),index=ids.index.tolist().index(4797) if 4797 in ids.index else 0,
            format_func=lambda i:f"{ids.loc[i,'desc_partida_especifica']} · {money(ids.loc[i,'monto_modificado_mensual'])} · #{i}",key="rad_partida")
        r=ids.loc[selected].to_dict()
    try:
        cls,prob=predecir(cargar_modelo(),r)
    except ValueError as e:
        st.error(str(e));st.stop()
    plan=float(r["monto_modificado_mensual"]);pagado=float(r["monto_pagado"]);av=pagado/plan
    heading("2. ¿Cuánto dinero se pagó?","Cifras del registro oficial seleccionado")
    c=st.columns(4)
    c[0].metric("Dinero previsto",money(plan),help=money(plan,False))
    c[1].metric("Dinero pagado",money(pagado),help=money(pagado,False))
    c[2].metric("Diferencia de pago",money(plan-pagado),help=money(plan-pagado,False))
    c[3].metric("Porcentaje pagado",pct(av))
    if 0<=av<=1:
        st.progress(av,text=f"Se registró el pago del {av:.1%} de lo previsto.")
    else:
        st.caption(f"Pago equivalente al {av:.1%} del monto previsto; revisar ajustes.")
    with st.expander("Ver información completa del presupuesto"):
        a,b=st.columns(2)
        a.metric("Presupuesto autorizado para el año",money(r["monto_aprobado"]),help=money(r["monto_aprobado"],False))
        b.metric("Presupuesto actualizado del año",money(r["monto_modificado"]),help=money(r["monto_modificado"],False))
        a.metric("Monto inicialmente previsto para el periodo",money(r["monto_aprobado_mensual"]),help=money(r["monto_aprobado_mensual"],False))
        b.metric("Monto actualizado del periodo",money(plan),help=money(plan,False))
    heading("3. ¿Qué encontró la inteligencia artificial?","Estimación basada en el modelo entrenado")
    left,right=st.columns([1,1.05])
    with left:
        color=GOLD if cls else MINT
        st.markdown(f'<div class="risk"><div class="sectionlabel">Señal estimada de pago bajo</div><div class="risknum" style="color:{color}">{prob:.1%}</div><div class="riskbar"><div style="height:100%;width:{prob*100:.1f}%;background:{color};border-radius:20px"></div></div><span class="risk-chip {"high" if cls else "low"}">{"Revisión prioritaria" if cls else "Seguimiento habitual"}</span><small>Estimación del modelo · no es el porcentaje realmente pagado</small></div>',unsafe_allow_html=True)
    with right:
        st.subheader("¿Qué significa?")
        st.write("El modelo detectó características asociadas con pagos por debajo del 80% de lo previsto. Conviene revisar el caso con prioridad." if cls else "El modelo identificó una señal baja de pago inferior al 80%. Conviene mantener el seguimiento habitual.")
        st.write(f"**En los datos reales:** el pago registrado fue del **{av:.1%}**." )
        st.caption("La estimación ayuda a priorizar revisiones; no afirma que exista incumplimiento ni pronostica pagos futuros.")
    note("Para entender la diferencia, consulta el calendario de pagos, los ajustes autorizados y los resultados del servicio.")
    report={"tipo":"partida","entidad":estado,"institucion":ramo,"programa":prog,"concepto":r["desc_partida_especifica"],
            "registro":int(selected),"probabilidad_rezago":prob,"clase_estimada":cls,"criterio_pago_bajo":UMBRAL,
            "montos_planeacion":{c:float(r[c]) for c in MONTOS[:4]},"pago_observado":pagado,"avance_observado":av,
            "diferencia_pago":plan-pagado,"ciclo":2026,"fecha_del_periodo":"no disponible"}
    render_ai(report,"radar_ai","Funcionarios públicos")
    st.caption("La fuente y los detalles de evaluación están en «Cómo funciona».")

else:
    hero("TRANSPARENCIA Y CONFIANZA","Cómo funciona Presupuesto Inteligente MX",
         "Datos del presupuesto federal, un modelo de aprendizaje automático y un asistente de inteligencia artificial para facilitar la consulta y el seguimiento del gasto.")
    st.subheader("Tres pasos para entender el dinero público")
    a,b,c=st.columns(3)
    with a:civic_card("01","Datos oficiales","Se organizan los registros de la SHCP: institución, estado, destino y montos previstos y pagados.")
    with b:civic_card("02","Modelo de IA","Un modelo aprende patrones asociados con pagos inferiores al 80% de lo previsto.",True)
    with c:civic_card("03","Explicación útil","Groq genera explicaciones y recomendaciones a partir de la consulta; no sustituye una revisión documental.")
    st.subheader("¿Qué significan los datos?")
    st.markdown("- **Dinero previsto:** monto actualizado que se tenía previsto pagar.\n- **Dinero pagado:** pagos registrados en la fuente.\n- **Diferencia:** monto previsto menos lo pagado. No significa deuda ni dinero perdido.\n- **Concepto del gasto:** destino específico del dinero.\n- **Señal de IA:** estimación de un pago inferior al 80% de lo previsto; no es una predicción del cierre del año.")
    st.subheader("Resultados de las pruebas del modelo")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Aciertos en las pruebas",f"{m['accuracy']:.2%}")
    c2.metric("Exactitud balanceada",f"{m['balanced_accuracy']:.2%}")
    c3.metric("Detección de pagos bajos",f"{m['reporte']['1']['recall']:.2%}")
    c4.metric("ROC–AUC",f"{m['roc_auc']:.3f}")
    st.write(f"Se evaluaron {m['n_test']:,} registros de entidades que el modelo no había utilizado para aprender. Se entrenó con {m['n_train']:,} registros.")
    with st.expander("Ver detalles técnicos y matriz de evaluación"):
        a,b=st.columns([1,1])
        with a:
            st.subheader("Matriz de confusión")
            fig=go.Figure(go.Heatmap(z=m["matriz_confusion"],x=["Sin señal","Con señal"],y=["Sin señal","Con señal"],
                colorscale=[[0,"#F3F6F0"],[1,"#9FC8AC"]],text=m["matriz_confusion"],texttemplate="%{text:,}",textfont=dict(color="#122E22"),showscale=False))
            fig.update_layout(xaxis_title="Estimación",yaxis_title="Dato observado");fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style(fig,325),width="stretch",theme=None,config={"displaylogo":False})
        with b:
            st.write("Entidades reservadas para prueba: "+", ".join(m["entidades_test"])+".")
            st.caption(f"Referencia mayoritaria: {m['baseline_accuracy']:.2%}. Modelo: HistGradientBoostingClassifier, scikit-learn. Semilla: 42.")
        st.markdown("**Variables de entrada (17):** cuatro montos de planeación, dos cambios derivados y once atributos del presupuesto. Se excluye el pago observado como entrada.\n\n**Objetivo:** pago observado inferior al 80% del monto actualizado del periodo. El criterio del 80% es una referencia de análisis, no un umbral legal.")
        st.code(", ".join(m["variables"]),language=None)
        st.write(f"Registros originales: {m['calidad']['filas_originales']:,} · Columnas: {m['calidad']['columnas_originales']} · Nulos: {m['calidad']['nulos_originales']} · Duplicados: {m['calidad']['duplicados_exactos']} · Registros evaluables: {m['filas_elegibles']:,}")
        st.caption("El modelo utiliza una sola fotografía de 2026. No está validado para pronosticar meses futuros y su probabilidad no está calibrada. El radar requiere monto previsto positivo y pago no negativo; el explorador conserva los demás registros.")
        st.download_button("Descargar métricas del modelo",json.dumps(m,ensure_ascii=False,indent=2),"metricas_modelo.json","application/json")
    st.subheader("Fuente de información")
    st.markdown(f"[Presupuesto de Egresos de la Federación · Avance del gasto 2026]({FUENTE}) · SHCP · CC BY 4.0.")
    st.caption("El archivo no identifica la fecha exacta del periodo ni la unidad monetaria. Los datos se organizan sin modificar los importes originales. Este observatorio es independiente de las instituciones públicas.")
st.divider()
st.markdown('<div class="portal-footer"><div><strong>Presupuesto Inteligente MX</strong><br>Información pública para decisiones responsables.</div><div>Observatorio independiente · 2026<br>Fuente: SHCP / datos.gob.mx</div></div>',unsafe_allow_html=True)

"""Verify candidate references via Crossref (fallback OpenAlex); fuzzy title match >= 70.
Writes citation_pool.json + refs.bib + verification report."""
import json, sys, time, re, requests
from rapidfuzz import fuzz

UA = {"User-Agent": "paper-orchestra-refcheck/1.0"}
C = [  # (key, title as known, expected first-author surname, year)
 ("prashanth2014", "Automatic classification and prediction models for early Parkinson's disease diagnosis from SPECT imaging", "Prashanth", 2014),
 ("prashanth2016", "High-accuracy detection of early Parkinson's Disease through multimodal features and machine learning", "Prashanth", 2016),
 ("taylor2017", "Comparison of machine learning and semi-quantification algorithms for (I123)FP-CIT classification: the beginning of the end for semi-quantification?", "Taylor", 2017),
 ("oliveira2015", "Computer-aided diagnosis of Parkinson's disease based on [123I]FP-CIT SPECT binding potential images, using the voxels-as-features approach and support vector machines", "Oliveira", 2015),
 ("oliveira2018", "Extraction, selection and comparison of features for an effective automated computer-aided diagnosis of Parkinson's disease based on [123I]FP-CIT SPECT images", "Oliveira", 2018),
 ("tagare2017", "Voxel-based logistic analysis of PPMI control and Parkinson's disease DaTscans", "Tagare", 2017),
 ("choi2017", "Refining diagnosis of Parkinson's disease with deep learning-based interpretation of dopamine transporter imaging", "Choi", 2017),
 ("marek2011", "The Parkinson Progression Marker Initiative (PPMI)", "Marek", 2011),
 ("sarica2022", "Explainable machine learning with pairwise interactions for the classification of Parkinson's disease and SWEDD from clinical and imaging features", "Sarica", 2022),
 ("nori2019", "InterpretML: A Unified Framework for Machine Learning Interpretability", "Nori", 2019),
 ("lou2013", "Accurate intelligible models with pairwise interactions", "Lou", 2013),
 ("lou2012", "Intelligible models for classification and regression", "Lou", 2012),
 ("caruana2015", "Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission", "Caruana", 2015),
 ("rudin2019", "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead", "Rudin", 2019),
 ("nadeau2003", "Inference for the Generalization Error", "Nadeau", 2003),
 ("delong1988", "Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach", "DeLong", 1988),
 ("demsar2006", "Statistical comparisons of classifiers over multiple data sets", "Demšar", 2006),
 ("collins2024", "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods", "Collins", 2024),
 ("grinsztajn2022", "Why do tree-based models still outperform deep learning on typical tabular data?", "Grinsztajn", 2022),
 ("chen2016", "XGBoost: A Scalable Tree Boosting System", "Chen", 2016),
 ("ke2017", "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "Ke", 2017),
 ("breiman2001", "Random Forests", "Breiman", 2001),
 ("pedregosa2011", "Scikit-learn: Machine Learning in Python", "Pedregosa", 2011),
 ("mushta2025", "Exploring the Potential Imaging Biomarkers for Parkinson's Disease Using Machine Learning Approach", "Mushta", 2024),
 ("darcourt2010", "EANM procedure guidelines for brain neurotransmission SPECT using 123I-labelled dopamine transporter ligands, version 2", "Darcourt", 2010),
 ("djang2012", "SNM Practice Guideline for Dopamine Transporter Imaging with 123I-Ioflupane SPECT 1.0", "Djang", 2012),
 ("benamer2000", "Accurate differentiation of parkinsonism and essential tremor using visual assessment of [123I]-FP-CIT SPECT imaging: The [123I]-FP-CIT study group", "Benamer", 2000),
 ("poewe2017", "Parkinson disease", "Poewe", 2017),
 ("nicastro2019", "Classification of degenerative parkinsonism subtypes by support-vector-machine analysis and striatal 123I-FP-CIT indices", "Nicastro", 2019),
 ("martinezmurcia2014", "Parametrization of textural patterns in 123I-ioflupane imaging for the automatic detection of Parkinsonism", "Martinez-Murcia", 2014),
 ("iwabuchi2022", "Machine learning-based prediction of visual features of 123I-ioflupane SPECT", "Iwabuchi", 2022),
 ("hollmann2025", "Accurate predictions on small data with a tabular foundation model", "Hollmann", 2025),
 ("lundberg2017", "A Unified Approach to Interpreting Model Predictions", "Lundberg", 2017),
 ("bajaj2013", "Clinical utility of dopamine transporter single photon emission CT (DaT-SPECT) with (123I) ioflupane in diagnosis of parkinsonian syndromes", "Bajaj", 2013),
 ("vancalster2019", "Calibration: the Achilles heel of predictive analytics", "Van Calster", 2019),
 ("varma2006", "Bias in error estimation when using cross-validation for model selection", "Varma", 2006),
 ("magesh2020", "An Explainable Machine Learning Model for Early Detection of Parkinson's Disease using LIME on DaTSCAN Imagery", "Magesh", 2020),
 ("nazarahari2018", "Visual assessment versus semiquantitative analysis of DaTSCAN", "", 0),
]


def norm(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def crossref(t):
    r = requests.get("https://api.crossref.org/works", params={"query.bibliographic": t, "rows": 5}, headers=UA, timeout=30)
    r.raise_for_status()
    best = None
    for it in r.json()["message"]["items"]:
        ti = norm((it.get("title") or [""])[0])
        sc = fuzz.ratio(ti.lower(), t.lower())
        if best is None or sc > best[0]:
            best = (sc, it)
    return best


def openalex(t):
    r = requests.get("https://api.openalex.org/works", params={"search": t, "per-page": 5}, headers=UA, timeout=30)
    r.raise_for_status()
    best = None
    for it in r.json()["results"]:
        ti = norm(it.get("title"))
        sc = fuzz.ratio(ti.lower(), t.lower())
        if best is None or sc > best[0]:
            best = (sc, it)
    return best


pool, report = [], []
for key, title, au, yr in C:
    try:
        sc, it = crossref(title)
    except Exception as e:
        sc, it = 0, None
    src = "crossref"
    if sc < 70:
        try:
            sc2, it2 = openalex(title)
            if sc2 > sc:
                sc, it, src = sc2, it2, "openalex"
        except Exception:
            pass
    rec = {"key": key, "query": title, "score": sc, "source": src}
    if it and sc >= 70:
        if src == "crossref":
            authors = [f"{a.get('family','')}, {a.get('given','')}".strip(", ") for a in it.get("author", [])]
            y = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            rec.update(title=norm(it["title"][0]), authors=authors, year=y,
                       venue=norm((it.get("container-title") or [""])[0]) or it.get("publisher", ""),
                       volume=it.get("volume"), issue=it.get("issue"), pages=it.get("page"),
                       doi=it.get("DOI"), type=it.get("type"))
        else:
            authors = []
            for a in it.get("authorships", []):
                n = a["author"]["display_name"].split()
                authors.append(f"{n[-1]}, {' '.join(n[:-1])}")
            loc = (it.get("primary_location") or {}).get("source") or {}
            b = it.get("biblio") or {}
            rec.update(title=norm(it["title"]), authors=authors, year=it.get("publication_year"),
                       venue=loc.get("display_name", ""), volume=b.get("volume"), issue=b.get("issue"),
                       pages=(f"{b.get('first_page')}--{b.get('last_page')}" if b.get("first_page") else None),
                       doi=(it.get("doi") or "").replace("https://doi.org/", "") or None, type=it.get("type"))
        rec["first_author_ok"] = bool(authors) and (au == "" or au.lower().split()[-1] in authors[0].lower())
        pool.append(rec)
    report.append(rec)
    print(f"{key:22s} {src:8s} {sc:5.1f} {rec.get('year')} {rec.get('first_author_ok')} | {rec.get('title','-')[:80]} | {rec.get('venue','')[:40]}", flush=True)
    time.sleep(0.3)

json.dump(pool, open(sys.argv[1] + "/citation_pool.json", "w"), indent=1)
json.dump(report, open(sys.argv[1] + "/verification_report.json", "w"), indent=1)

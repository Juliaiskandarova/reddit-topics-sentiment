from pathlib import Path

import pandas as pd

OUT = Path("data/processed")

TECH = {
    "python": (r"\bpython\d*\b|\bdjango\b|\bflask\b|\bfastapi\b|\bpygame\b|\bpytest\b|\bpip\b", None),
    "js_ts": (r"\bjavascript\b|\bjs\b|\btypescript\b|\bnode\.?js\b|\bjquery\b|\bnpm\b|\bexpress\.?js\b|\bnext\.?js\b", None),
    "java": (r"\bjava\b|\bjvm\b|\bspring ?boot\b|\bmaven\b|\bjdk\b", None),
    "c_cpp": (r"c\+\+|\bcpp\b|\bscanf\b|\bprintf\b|\bmalloc\b|std::\w+|\bcout\b|\bsegfault\b",
              r"\bC language\b|\bC programming\b|\bin C\b|\bC/C\+\+|\bC and C\+\+|\bC or C\+\+|\[C\]|\bC (?:book|course|compiler|code|program\w*)\b"),
    "csharp": (r"(?<!\w)c#|\bcsharp\b|\bdotnet\b|(?<!\w)\.net\b|\basp\.net\b", None),
    "rust": (r"\brust\b|\brustlang\b", None),
    "go": (r"\bgolang\b", r"\bGo (?:language|programming|lang)\b|\bin Go\b|\blearn(?:ing)? Go\b"),
    "r": (r"\bggplot2?\b|\btidyverse\b|\br-?studio\b|\bdplyr\b",
          r"\bR (?:language|programming|studio|markdown|package|code|script|shiny)\b|\bin R\b|\blearn(?:ing)? R\b|\bR (?:and|or|vs\.?) Python\b|\bPython (?:and|or|vs\.?) R\b"),
    "sql_db": (r"\w*sql\w*|\bpostgres\w*\b|\bsqlite\b|\bmongodb\b|\bdatabases?\b|\bnosql\b|\bredis\b|\bsnowflake\b|\bbigquery\b|\bkafka\b|\belasticsearch\b|\bfirebase\b|\bsupabase\b|\bdynamodb\b|\bqueries\b|\bquery\b", None),
    "web": (r"\bhtml5?\b|\bcss3?\b|\btailwind\b|\bbootstrap\b|\bangular\w*\b|\bvue(?:\.?js)?\b|\bsvelte\b|\bnext\.?js\b|\breact\.?js\b|\breact native\b|\bfront ?end\b|\bback ?end\b|\bfull ?stack\b|\bweb dev\w*\b|\bwordpress\b|\bweb ?sites?\b|\bweb ?pages?\b|\bweb ?apps?\b|\bweb applications?\b|\bwebpack\b|\bweb ?scrap\w*\b|\bhosting\b|\bweb3\b|\brest(?:ful)? apis?\b",
            r"\bReact\b"),
    "mobile": (r"\bandroid\b|\bios\b|\bflutter\b|\bkotlin\b|\bswiftui\b|\bmobile\b|\b(?:iphone|ipad|phone) apps?\b|\bapp (?:development|developers?|store)\b|\bplay store\b|\bxcode\b|\breact native\b|\bionic\b",
               r"\bSwift\b"),
    "gamedev": (r"\bunity\b|\bunreal\b|\bgodot\b|\bpygame\b|\bgame ?dev\w*\b|\bgame engine\b|\bgame ideas?\b", None),
    "ml": (r"\bmachine learning\b|\bml\b|\bdeep learning\b|\bneural\b|\bpytorch\b|\btensorflow\b|\bkeras\b|\bscikit\b|\bsklearn\b|\bxgboost\b|\bcomputer vision\b|\bnlp\b|\bkaggle\b|\bcnns?\b|\brnns?\b|\blstm\b|\byolo\b|\bobject detection\b|\bvision[- ]language\b|\bmle\b|\bprediction\b|\bclustering\b|\bembeddings?\b|\bmlops\b|\btransformers?\b|\bfine[- ]?tun\w*\b|\bimage (?:recognition|classification)\b|\banomaly detection\b|\bregression\b|\brandom forest\b|\bmlflow\b|\btopic model\w*\b|\bstat(?:istical)? learning\b|\bunder ?sampling\b|\bover ?sampling\b|\bsmote\b|\bcross[- ]validation\b|\boverfit\w*\b|\bhyperparameter\w*\b|\bfeature (?:engineering|selection|importance)\b", None),
    "data_bi": (r"\bpandas\b|\bnumpy\b|\bmatplotlib\b|\bjupyter\b|\btableau\b|\bpower ?bi\b|\bpower ?automate\b|\bexcel\b|\bgoogle sheets\b|\bcsv\b|\bdata visuali\w*\b|\bdashboards?\b|\bpyspark\b|\bspark\b|\betl\b|\bdata ?sets?\b|\bdata ?frames?\b|\bdata (?:cleaning|extraction|bias|wrangling|mining|modeling)\b|\bnull values?\b|\bcharts?\b|\bscatter ?plots?\b|\bcorrelations?\b|\bword ?clouds?\b|\bassociation analysis\b|\bstatistical (?:analysis|tests?|model\w*)\b|\bhypothesis test\w*\b|\bp-values?\b", None),
    "ai_llm": (r"\bai\b|\bchatgpt\b|\bgpt[- ]?\d*\b|\bllms?\b|\bcopilot\b|\bopenai\b|\bllama\b|\bgenerative\b|\bartificial intelligence\b|\bhugging ?face\b|\blangchain\b",
               r"\bClaude\b|\bGemini\b"),
    "devops": (r"\bgit\b|\bgithub\b|\bgitlab\b|\bdocker\b|\bkubernetes\b|\bk8s\b|\blinux\b|\bbash\b|\bterminal\b|\bcommand[- ]?line\b|\baws\b|\bazure\b|\bgcp\b|\bcloud\b|\bci/cd\b|\bdevops\b|\bvs ?code\b|\bvim\b|\bls\b|\bssh\b|\bshell\b|\bcli\b|\bversion control\b", None),
    "algo": (r"\balgorithms?\b|\bdata structures?\b|\bleetcode\b|\bbig ?o\b|\brecursion\b|\bdsa\b|\bhackerrank\b|\bcodewars\b|\bcompetitive programming\b|\bsearch trees?\b|\bbinary trees?\b|\blinked lists?\b|\bhash ?(?:map|table)s?\b|\bbreadth[- ]first\b|\bdepth[- ]first\b|\bdynamic programming\b|\bsorting\b|\bbfs\b|\bdfs\b", None),
    "other_lang": (r"\bphp\b|\bruby\b|\brails\b|\bscala\b|\bhaskell\b|\bperl\b|\bmatlab\b|\blua\b|\bdart\b|\bassembly\b|\bvba\b|\bfortran\b|\bcobol\b|\belixir\b|\bclojure\b|\blisp\b|\bgroovy\b|\bpascal\b|\bdelphi\b|\bobjective-?c\b|\berlang\b|\bocaml\b",
                   r"\bJulia\b"),
}
codes = list(TECH)

df = pd.read_parquet("data/processed/posts_clean.parquet",
                     columns=["id", "subreddit", "created", "year", "title"])

for code, (pat_i, pat_s) in TECH.items():
    m = df["title"].str.contains(pat_i, case=False, regex=True)
    if pat_s:
        m = m | df["title"].str.contains(pat_s, case=True, regex=True)
    df[code] = m

df["n_techs"] = df[codes].sum(axis=1)
df["other"] = df["n_techs"] == 0

lab = pd.Series("", index=df.index)
for c in codes:
    lab = lab + df[c].map({True: c + ";", False: ""})
df["labels"] = lab.str.rstrip(";").replace("", "other")

df.to_parquet(OUT / "posts_tech.parquet", index=False)

print("=== Share of titles with no technology (other), % ===")
print((df.groupby("subreddit")["other"].mean() * 100).round(1))
print("\n=== Share of titles with 2+ technologies, % ===")
print((df.groupby("subreddit")["n_techs"].apply(lambda s: (s >= 2).mean() * 100)).round(1))
print("\n=== Share of titles by technology, % ===")
print((df.groupby("subreddit")[codes].mean() * 100).round(2).T)
print("\n=== Random titles labeled 'other' ===")
for sub, g in df[df["other"]].groupby("subreddit"):
    print(sub)
    for t in g["title"].sample(10, random_state=3):
        print("  -", t[:100])
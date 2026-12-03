"""App. F.9:
compute_effort.csv and training_jobs.csv from the Slurm logs,
compute_effort_coder7b.csv from HTCondor's.

ssh <cluster> 'cd <repo>/logs && ERRVERIF_STORE=<project store>/errverif python3 -' < parse_logs.py > measured/compute_effort.csv
ssh <cluster> 'cd <repo>/logs && python3 - training' < parse_logs.py > measured/training_jobs.csv
python3 ablations/cost/parse_logs.py coder7b <folder with Coder-7B's HTCondor logs>
"""
import collections, csv, datetime, glob, os, re, subprocess, sys

SIMLOGS = os.path.expandvars("$SCRATCH/rebuttal/logs")
PAIRS = {"math_qwen25_7b_sgd_drgrpo": ["qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_p1024m256s43", "qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_p1024m256s43r1"],
         "math_qwen25_1_5b": ["qwen2_5_1_5b_math_tok4096_tmp1_tp1_ct0_pt017d89_p1024m256s43"],
         "math_llama31_8b_base_bs120": ["llama_3_1_8b_math_tok4096_tmp1_tp1_ct0_pt017d89_lv12_p1024m256s43"],
         "mbpp_qwen25_coder_1_5b": ["qwen2_5_coder_1_5b_mbpp_tok1024_tmp1_tp1_ct0_pta22b34_p377m256s43"]}
JUDGES = ("gemma12b", "llama3b", "llama8b", "qwen05b", "qwen15b", "qwen3b", "qwen7b")
TEMPLATES = ("equiv", "nogold", "nogold_work")
mode = sys.argv[1] if len(sys.argv) > 1 else "stages"
jid = lambda f: re.search(r"-(\d+)\.out", f).group(1)
norm = lambda s: s.replace("_lv12", "")
read = lambda f: open(f, errors="ignore").read().replace("\r", "\n")
seconds = lambda hms: sum(int(x) * 60 ** i for i, x in enumerate(reversed(hms.split(":"))))
BAR = re.compile(r"(Adding requests|Processed prompts): 100%\|[^|\n]*\| (\d+)/\2 \[((?:\d+:)?\d+:\d+)<00:00, (?:[^\]\n]*?input: ([\d.]+))?")
READY = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[llm\.py:\d+\] Supported.tasks")


def generation_end(text, start):
    ready = datetime.datetime.strptime("{} {}".format(start.year, READY.findall(text)[-1]), "%Y %m-%d %H:%M:%S")
    loading = (ready - start).total_seconds()
    assert 0 < loading < 1800, loading
    longest = collections.defaultdict(int)
    for kind, _, hms, _ in BAR.findall(text):
        longest[kind] = max(longest[kind], seconds(hms))
    assert longest["Processed prompts"] > 0
    return loading + sum(longest.values())


def template_seconds(text):
    scored = re.findall(r"\[judge:([\w.-]+)\](?: \[shard \d+/\d+\])?: (\d+) scored", text)
    sizes = {k for _, k in scored}
    bars = collections.OrderedDict(((n, hms, speed), seconds(hms)) for kind, n, hms, speed in BAR.findall(text)
                                   if kind == "Processed prompts" and n in sizes)
    assert [n for n, _, _ in bars] == [k for _, k in scored], (len(bars), len(scored))
    assert len(set(collections.Counter(name for name, _ in scored).values())) == 1
    out = collections.Counter()
    for t, (name, _) in zip(bars.values(), scored):
        out[name] += t
    return out


if mode == "coder7b":
    logs = sys.argv[2]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured", "compute_effort_coder7b.csv")
    events = re.findall(r"^(\d{3}) \((\d+\.\d{3})\.\d{3}\) (\S+ \S+) ", read(os.path.join(logs, "gen_coder7b.condor.log")), re.M)
    when = lambda s: datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    start = {j: when(t) for code, j, t in events if code == "001"}
    end = {j: when(t) for code, j, t in events if code == "005"}
    rows = list(csv.DictReader(open(path)))
    fields = [f for f in rows[0] if f not in ("generation_s", "counted_s")]
    fields.insert(fields.index("gpu_h"), "counted_s")
    judge_jobs = collections.defaultdict(list)
    for r in rows:
        r["counted_s"] = r["wall_s"]
        if r["stage"] == "bank":
            assert (end[r["job"]] - start[r["job"]]).total_seconds() == float(r["wall_s"]), r["job"]
            shard = os.path.join(logs, "gen_coder7b.shard{}".format(re.search(r"shard(\d+)of", r["artifact"]).group(1)))
            r["counted_s"] = "{:.0f}".format(generation_end(read(shard + ".log") + read(shard + ".err"), start[r["job"]]))
        if r["stage"] == "judge":
            judge_jobs[r["job"]].append(r)
    for job in judge_jobs.values():
        wall = float(job[0]["wall_s"])
        job.sort(key=lambda r: -float(r["end_minus_file_s"]))
        written = [wall - float(r["end_minus_file_s"]) for r in job]
        assert len(job) == 3 and 0 < written[0] < written[1] < written[2] < wall, job[0]["job"]
        for r, before, at in zip(job, [0] + written, written):
            r["share"] = "{:.4f}".format((at - before) / wall)
    for r in rows:
        r["gpu_h"] = "{:.4f}".format(float(r["counted_s"]) * float(r["gpus"]) * float(r["share"]) / 3600)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sys.exit()

out = subprocess.run("sacct -X -n -P -S 2026-07-01 --delimiter=@ --format=JobID,JobName,State,Start,End,ElapsedRaw,AllocTRES%80".split(),
                     stdout=subprocess.PIPE, universal_newlines=True, env=dict(os.environ, SLURM_TIME_FORMAT="%s")).stdout
J = {}
for l in out.splitlines():
    p = l.split("@")
    g = re.search(r"gres/gpu=(\d+)", p[6]) if len(p) > 6 else None
    if g and p[3].isdigit():
        J[p[0]] = dict(name=p[1], state=p[2].split()[0], start=int(p[3]), end=int(p[4]) if p[4].isdigit() else 0,
                       wall=int(p[5]), gpus=int(g.group(1)))

if mode == "training":
    print("job,state,start,end,wall_s,gpus")
    for j, x in sorted(J.items()):
        if x["name"] == "errverif-verl":
            print("{},{},{},{},{},{}".format(j, x["state"], x["start"], x["end"], x["wall"], x["gpus"]))
    sys.exit()

STORE = os.environ["ERRVERIF_STORE"]
local = lambda epoch: datetime.datetime.fromtimestamp(epoch)
cand = collections.defaultdict(list)
counted = {}
for f in glob.glob("slurm-errverif-banks-*.out"):
    t = read(f)
    w = re.findall(r"shard (\d+)/(\d+): \d+ row\(s\) -> (\S+?)\.genshard\d+of\d+\.pt", t)
    if w and jid(f) in J:
        counted[jid(f)] = generation_end(t, local(J[jid(f)]["start"]))
        for i, n, stem in w:
            cand[("bank", norm(stem), int(i), int(n))].append((jid(f), 1.0 / max(len(w), J[jid(f)]["gpus"])))
for f in glob.glob("slurm-errverif-build-Z-*.out"):
    w = re.findall(r"wrote \S*?grams/(\S+?)_k2048_sketchZ(\d+)of(\d+)\.pt", read(f))
    for stem, i, n in w:
        if jid(f) in J:
            cand[("kernel", norm(stem), int(i), int(n))].append((jid(f), 1.0 / max(len({x[1] for x in w}), J[jid(f)]["gpus"])))
judge_log = {}
for f in glob.glob("slurm-errverif-judge-*.out"):
    w = re.findall(r"\[judge:([\w-]+)\] merged \d+ shards -> (\S+?)\.judge_", read(f))
    if w and jid(f) in J:
        judge_log[jid(f)] = f
        for a, stem in w:
            cand[("judge", norm(stem), a)].append((jid(f), a))
sim = {}
for f in sorted(glob.glob(SIMLOGS + "/rebuttal-kctl-*.out")):
    t = read(f)
    s = [re.search(p, t, re.M) for p in (r"^(\w+) \{.*\} gpus (\d+)", r"loaded in (\d+)s", r"blocks in (\d+)s", r"^full: (\d+)s")]
    if all(s) and jid(f) in J and J[jid(f)]["state"] == "COMPLETED":
        sim[s[0].group(1)] = (jid(f), int(s[0].group(2)), sum(int(x.group(1)) for x in s[1:]))


print("stage,pair,artifact,job,state,wall_s,gpus,share,counted_s,gpu_h,end_minus_file_s")
missing = []


def row(stage, pair, art, c, path):
    if not c:
        missing.append(art)
        print("# missing {} {} {}".format(stage, pair, art), file=sys.stderr)
        return
    mt = os.path.getmtime(path) if os.path.exists(path) else 0
    done = [x for x in c if J[x[0]]["state"] == "COMPLETED"] or c
    j, sh = min(done, key=lambda x: abs(J[x[0]]["end"] - mt))
    if stage == "judge":
        spent = template_seconds(read(judge_log[j]))
        assert len(spent) == 4 and sh in spent, (j, sorted(spent))
        sh = spent[sh] / sum(spent.values())
    x = J[j]
    gap = int(x["end"] - mt) if mt else ""
    s = counted.get(j, x["wall"])
    print("{},{},{},{},{},{},{},{:.4f},{:.0f},{:.4f},{}".format(stage, pair, art, j, x["state"], x["wall"], x["gpus"], sh, s,
                                                             s * x["gpus"] * sh / 3600, gap))


for pair, stems in PAIRS.items():
    for s in stems:
        for stage, path in (("bank", "{}/banks/{}.jsonl".format(STORE, s)), ("kernel", None)):
            n = max([k[3] for k in cand if k[0] == stage and k[1] == norm(s)] or [0])
            for i in range(n):
                p = path or "{}/grams/{}_k2048_sketchZ{}of{}.pt".format(STORE, s, i, n)
                row(stage, pair, "{}_{}{}of{}".format(s, "shard" if stage == "bank" else "Z", i, n), cand[(stage, norm(s), i, n)], p)
    for jd in JUDGES:
        for t in TEMPLATES:
            for s in stems:
                row("judge", pair, "{}.{}-{}".format(s, jd, t), cand[("judge", norm(s), jd + "-" + t)], "{}/banks/{}.judge_{}-{}.jsonl".format(STORE, s, jd, t))
    if pair in sim:
        j, g, sec = sim[pair]
        print("simulation,{},all 126 verifiers on the full kernel,{},{},{},{},1.0000,{},{:.4f},".format(pair, j, J[j]["state"], J[j]["wall"], g, sec, sec * g / 3600))
    else:
        missing.append(pair)
        print("# missing simulation " + pair, file=sys.stderr)
print("# {} artifacts without a job".format(len(missing)), file=sys.stderr)

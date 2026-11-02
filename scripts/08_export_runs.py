import argparse, json, re
from datetime import datetime, timezone
from pathlib import Path

# cell -> {arm: "<project>/<run id>"}: the paper's runs, one W&B run per arm
RUNS = {
    "math_llama31_8b_base_bs120": {
        "judge:gemma12b-equiv@0.9":       "errverif-llama8b-bs120/3bofleev",
        "judge:gemma12b-nogold":          "errverif-llama8b-bs120/hag848g4",
        "judge:gemma12b-nogold_work@0.1": "errverif-llama8b-bs120/ijkhdctd",
        "judge:llama3b-equiv@0.7":        "errverif-llama8b-bs120/g1e5v24n",
        "judge:llama3b-nogold@0.2":       "errverif-llama8b-bs120/wknlm5rz",
        "judge:llama3b-nogold_work@0.3":  "errverif-llama8b-bs120/bof1ks58",
        "judge:llama8b-equiv@0.1":        "errverif-llama8b-bs120/s3pqt9u9",
        "judge:llama8b-nogold@0.3":       "errverif-llama8b-bs120/yydb4yu5",
        "judge:llama8b-nogold_work@0.2":  "errverif-llama8b-bs120/h0mbek5d",
        "judge:qwen05b-equiv@0.1":        "errverif-llama8b-bs120/8fwm6neu",
        "judge:qwen05b-nogold@0.9":       "errverif-llama8b-bs120/a9rbkhcm",
        "judge:qwen05b-nogold_work@0.2":  "errverif-llama8b-bs120/tfo2lxz8",
        "judge:qwen15b-equiv@0.2":        "errverif-llama8b-bs120/2izs5501",
        "judge:qwen15b-nogold@0.3":       "errverif-llama8b-bs120/ut3bj5ai",
        "judge:qwen15b-nogold_work@0.9":  "errverif-llama8b-bs120/ht8gvcq9",
        "judge:qwen3b-equiv@0.3":         "errverif-llama8b-bs120/ey1nvje8",
        "judge:qwen3b-nogold":            "errverif-llama8b-bs120/8r5u7ofl",
        "judge:qwen3b-nogold_work@0.2":   "errverif-llama8b-bs120/j035ximn",
        "judge:qwen7b-equiv":             "errverif-llama8b-bs120/whwj896u",
        "judge:qwen7b-nogold@0.2":        "errverif-llama8b-bs120/qfshyqgo",
        "judge:qwen7b-nogold_work":       "errverif-llama8b-bs120/e44e2aa0",
    },
    "math_qwen25_1_5b": {
        "judge:gemma12b-equiv": "errverif-math-qwen15b/bshgfnut",
        "judge:gemma12b-equiv@0.1": "errverif-math-qwen15b/ymbzrj3u",
        "judge:gemma12b-equiv@0.2": "errverif-math-qwen15b/nl4k38k0",
        "judge:gemma12b-equiv@0.3": "errverif-math-qwen15b/b9u7klf9",
        "judge:gemma12b-equiv@0.7": "errverif-math-qwen15b/c73fbyw5",
        "judge:gemma12b-equiv@0.9": "errverif-math-qwen15b/pm1shl0g",
        "judge:gemma12b-nogold": "errverif-math-qwen15b/f152ip8o",
        "judge:gemma12b-nogold@0.1": "errverif-math-qwen15b/bhadve4r",
        "judge:gemma12b-nogold@0.2": "errverif-math-qwen15b/67nblqhl",
        "judge:gemma12b-nogold@0.3": "errverif-math-qwen15b/zorgf04n",
        "judge:gemma12b-nogold@0.7": "errverif-math-qwen15b/tpk9bzvu",
        "judge:gemma12b-nogold@0.9": "errverif-math-qwen15b/u6urx3cm",
        "judge:gemma12b-nogold_work": "errverif-math-qwen15b/kdwwsqp0",
        "judge:gemma12b-nogold_work@0.1": "errverif-math-qwen15b/z4f40r85",
        "judge:gemma12b-nogold_work@0.2": "errverif-math-qwen15b/5wcuhz1n",
        "judge:gemma12b-nogold_work@0.3": "errverif-math-qwen15b/o3ayawd1",
        "judge:gemma12b-nogold_work@0.7": "errverif-math-qwen15b/dp7vg1u8",
        "judge:gemma12b-nogold_work@0.9": "errverif-math-qwen15b/h6mvr387",
        "judge:llama3b-equiv": "errverif-math-qwen15b/r5yjhr8c",
        "judge:llama3b-equiv@0.1": "errverif-math-qwen15b/qwzlc10g",
        "judge:llama3b-equiv@0.2": "errverif-math-qwen15b/7xe4i8la",
        "judge:llama3b-equiv@0.3": "errverif-math-qwen15b/pr4l93o5",
        "judge:llama3b-equiv@0.7": "errverif-math-qwen15b/oceuyw76",
        "judge:llama3b-equiv@0.9": "errverif-math-qwen15b/nsvss1eb",
        "judge:llama3b-nogold": "errverif-math-qwen15b/juhnc5un",
        "judge:llama3b-nogold@0.1": "errverif-math-qwen15b/3tig2jfy",
        "judge:llama3b-nogold@0.2": "errverif-math-qwen15b/d0bt7ti3",
        "judge:llama3b-nogold@0.3": "errverif-math-qwen15b/57ghqemz",
        "judge:llama3b-nogold@0.7": "errverif-math-qwen15b/je3v88jx",
        "judge:llama3b-nogold@0.9": "errverif-math-qwen15b/mph0wgmx",
        "judge:llama3b-nogold_work": "errverif-math-qwen15b/5z4qpmox",
        "judge:llama3b-nogold_work@0.1": "errverif-math-qwen15b/s70dtdvg",
        "judge:llama3b-nogold_work@0.2": "errverif-math-qwen15b/lvva32oc",
        "judge:llama3b-nogold_work@0.3": "errverif-math-qwen15b/gm0rnc5x",
        "judge:llama3b-nogold_work@0.7": "errverif-math-qwen15b/kcbqaf3h",
        "judge:llama3b-nogold_work@0.9": "errverif-math-qwen15b/gndhe302",
        "judge:llama8b-equiv": "errverif-math-qwen15b/5y8q7trw",
        "judge:llama8b-equiv@0.1": "errverif-math-qwen15b/y72i18fe",
        "judge:llama8b-equiv@0.2": "errverif-math-qwen15b/3bhfjfvf",
        "judge:llama8b-equiv@0.3": "errverif-math-qwen15b/p6stb9n6",
        "judge:llama8b-equiv@0.7": "errverif-math-qwen15b/3d2qublr",
        "judge:llama8b-equiv@0.9": "errverif-math-qwen15b/ivtmmrk8",
        "judge:llama8b-nogold": "errverif-math-qwen15b/cpoo4hla",
        "judge:llama8b-nogold@0.1": "errverif-math-qwen15b/nt4mio1f",
        "judge:llama8b-nogold@0.2": "errverif-math-qwen15b/nn6yxry9",
        "judge:llama8b-nogold@0.3": "errverif-math-qwen15b/yyd2cz8i",
        "judge:llama8b-nogold@0.7": "errverif-math-qwen15b/rilvzb4b",
        "judge:llama8b-nogold@0.9": "errverif-math-qwen15b/zqqf8mft",
        "judge:llama8b-nogold_work": "errverif-math-qwen15b/evvm37go",
        "judge:llama8b-nogold_work@0.1": "errverif-math-qwen15b/hwka0yhk",
        "judge:llama8b-nogold_work@0.2": "errverif-math-qwen15b/btkolk54",
        "judge:llama8b-nogold_work@0.3": "errverif-math-qwen15b/slqlfl1m",
        "judge:llama8b-nogold_work@0.7": "errverif-math-qwen15b/whpmqwq8",
        "judge:llama8b-nogold_work@0.9": "errverif-math-qwen15b/sk7rl7jn",
        "judge:qwen05b-equiv": "errverif-math-qwen15b/x5yyuzp0",
        "judge:qwen05b-equiv@0.1": "errverif-math-qwen15b/afsd2bfc",
        "judge:qwen05b-equiv@0.2": "errverif-math-qwen15b/m50v4zd4",
        "judge:qwen05b-equiv@0.3": "errverif-math-qwen15b/10asmzsy",
        "judge:qwen05b-equiv@0.7": "errverif-math-qwen15b/u90gm2dy",
        "judge:qwen05b-equiv@0.9": "errverif-math-qwen15b/7r7k89ps",
        "judge:qwen05b-nogold": "errverif-math-qwen15b/fbvaajrv",
        "judge:qwen05b-nogold@0.1": "errverif-math-qwen15b/27qg1x6l",
        "judge:qwen05b-nogold@0.2": "errverif-math-qwen15b/2d8pjbqb",
        "judge:qwen05b-nogold@0.3": "errverif-math-qwen15b/kmtscsko",
        "judge:qwen05b-nogold@0.7": "errverif-math-qwen15b/r04unjxv",
        "judge:qwen05b-nogold@0.9": "errverif-math-qwen15b/hj5idekp",
        "judge:qwen05b-nogold_work": "errverif-math-qwen15b/s07ik4sc",
        "judge:qwen05b-nogold_work@0.1": "errverif-math-qwen15b/78pe78s8",
        "judge:qwen05b-nogold_work@0.2": "errverif-math-qwen15b/032lyzqo",
        "judge:qwen05b-nogold_work@0.3": "errverif-math-qwen15b/ohjiabvh",
        "judge:qwen05b-nogold_work@0.7": "errverif-math-qwen15b/j73ga0zs",
        "judge:qwen05b-nogold_work@0.9": "errverif-math-qwen15b/xm6z835z",
        "judge:qwen15b-equiv": "errverif-math-qwen15b/7hahl7pm",
        "judge:qwen15b-equiv@0.1": "errverif-math-qwen15b/v2u1vw0n",
        "judge:qwen15b-equiv@0.2": "errverif-math-qwen15b/54e81d0n",
        "judge:qwen15b-equiv@0.3": "errverif-math-qwen15b/4kueu3kw",
        "judge:qwen15b-equiv@0.7": "errverif-math-qwen15b/bsrz57lu",
        "judge:qwen15b-equiv@0.9": "errverif-math-qwen15b/z8qp1v27",
        "judge:qwen15b-nogold": "errverif-math-qwen15b/t4tl53ct",
        "judge:qwen15b-nogold@0.1": "errverif-math-qwen15b/fqqnrp12",
        "judge:qwen15b-nogold@0.2": "errverif-math-qwen15b/b1glv1sz",
        "judge:qwen15b-nogold@0.3": "errverif-math-qwen15b/20jtqvx0",
        "judge:qwen15b-nogold@0.7": "errverif-math-qwen15b/qovggz5y",
        "judge:qwen15b-nogold@0.9": "errverif-math-qwen15b/g11v09ul",
        "judge:qwen15b-nogold_work": "errverif-math-qwen15b/4fp1l911",
        "judge:qwen15b-nogold_work@0.1": "errverif-math-qwen15b/wphofes8",
        "judge:qwen15b-nogold_work@0.2": "errverif-math-qwen15b/kzqi575c",
        "judge:qwen15b-nogold_work@0.3": "errverif-math-qwen15b/z3xccamm",
        "judge:qwen15b-nogold_work@0.7": "errverif-math-qwen15b/zgqnl690",
        "judge:qwen15b-nogold_work@0.9": "errverif-math-qwen15b/kincu52z",
        "judge:qwen3b-equiv": "errverif-math-qwen15b/4geocdj5",
        "judge:qwen3b-equiv@0.1": "errverif-math-qwen15b/kpbjb3pd",
        "judge:qwen3b-equiv@0.2": "errverif-math-qwen15b/aeaxzsam",
        "judge:qwen3b-equiv@0.3": "errverif-math-qwen15b/ri2nmzwn",
        "judge:qwen3b-equiv@0.7": "errverif-math-qwen15b/xswjekk0",
        "judge:qwen3b-equiv@0.9": "errverif-math-qwen15b/ucj4yv6h",
        "judge:qwen3b-nogold": "errverif-math-qwen15b/wht6uoiv",
        "judge:qwen3b-nogold@0.1": "errverif-math-qwen15b/d3ar27rr",
        "judge:qwen3b-nogold@0.2": "errverif-math-qwen15b/dnnf3zso",
        "judge:qwen3b-nogold@0.3": "errverif-math-qwen15b/ucbjrbu8",
        "judge:qwen3b-nogold@0.7": "errverif-math-qwen15b/ok9owgl1",
        "judge:qwen3b-nogold@0.9": "errverif-math-qwen15b/zsemnxlo",
        "judge:qwen3b-nogold_work": "errverif-math-qwen15b/2n3wyowu",
        "judge:qwen3b-nogold_work@0.1": "errverif-math-qwen15b/ckbnpaxa",
        "judge:qwen3b-nogold_work@0.2": "errverif-math-qwen15b/ap9f2n91",
        "judge:qwen3b-nogold_work@0.3": "errverif-math-qwen15b/qud9gy1z",
        "judge:qwen3b-nogold_work@0.7": "errverif-math-qwen15b/22ralx7e",
        "judge:qwen3b-nogold_work@0.9": "errverif-math-qwen15b/x4udfjv7",
        "judge:qwen7b-equiv": "errverif-math-qwen15b/9ek31f8t",
        "judge:qwen7b-equiv@0.1": "errverif-math-qwen15b/xx26aywe",
        "judge:qwen7b-equiv@0.2": "errverif-math-qwen15b/lf9hjevg",
        "judge:qwen7b-equiv@0.3": "errverif-math-qwen15b/kz5ducy6",
        "judge:qwen7b-equiv@0.7": "errverif-math-qwen15b/j5blp4sx",
        "judge:qwen7b-equiv@0.9": "errverif-math-qwen15b/7ycsyoa6",
        "judge:qwen7b-nogold": "errverif-math-qwen15b/2oqvma6a",
        "judge:qwen7b-nogold@0.1": "errverif-math-qwen15b/e0vu1hz5",
        "judge:qwen7b-nogold@0.2": "errverif-math-qwen15b/uk3xip02",
        "judge:qwen7b-nogold@0.3": "errverif-math-qwen15b/z956dibo",
        "judge:qwen7b-nogold@0.7": "errverif-math-qwen15b/fur4kma7",
        "judge:qwen7b-nogold@0.9": "errverif-math-qwen15b/vq70gyur",
        "judge:qwen7b-nogold_work": "errverif-math-qwen15b/yyed6yu3",
        "judge:qwen7b-nogold_work@0.1": "errverif-math-qwen15b/f4gqb3mn",
        "judge:qwen7b-nogold_work@0.2": "errverif-math-qwen15b/imp0udrw",
        "judge:qwen7b-nogold_work@0.3": "errverif-math-qwen15b/wqgvewv3",
        "judge:qwen7b-nogold_work@0.7": "errverif-math-qwen15b/yfbdiwxb",
        "judge:qwen7b-nogold_work@0.9": "errverif-math-qwen15b/sf02dvja",
    },
    "math_qwen25_7b_sgd_drgrpo": {
        "judge:gemma12b-equiv": "errverif-math7b-v3/ea8ywe4k",
        "judge:gemma12b-equiv@0.1": "errverif-math7b-v3/y3i2tf6r",
        "judge:gemma12b-equiv@0.2": "errverif-math7b/lk24m8ez",
        "judge:gemma12b-equiv@0.3": "errverif-math7b-v3/3bo37fzl",
        "judge:gemma12b-equiv@0.7": "errverif-math7b/oukp063h",
        "judge:gemma12b-equiv@0.9": "errverif-math7b-v3/blyxg4c1",
        "judge:gemma12b-nogold": "errverif-math7b-v3/dsbouzcu",
        "judge:gemma12b-nogold@0.1": "errverif-math7b/l25nordi",
        "judge:gemma12b-nogold@0.2": "errverif-math7b/i8hhs4xe",
        "judge:gemma12b-nogold@0.3": "errverif-math7b-v3/98fo1qhu",
        "judge:gemma12b-nogold@0.7": "errverif-math7b/5fqsjn0n",
        "judge:gemma12b-nogold@0.9": "errverif-math7b/ta6tzruq",
        "judge:gemma12b-nogold_work": "errverif-math7b-v3/e7ky68rk",
        "judge:gemma12b-nogold_work@0.1": "errverif-math7b-v3/4hg50gyt",
        "judge:gemma12b-nogold_work@0.2": "errverif-math7b/1ct5cbhz",
        "judge:gemma12b-nogold_work@0.3": "errverif-math7b-v3/2aigy69d",
        "judge:gemma12b-nogold_work@0.7": "errverif-math7b-v3/24nvi39e",
        "judge:gemma12b-nogold_work@0.9": "errverif-math7b/ej4y7zc6",
        "judge:llama3b-equiv": "errverif-math7b-v3/y6oe9bot",
        "judge:llama3b-equiv@0.1": "errverif-math7b-v3/5ds6z00c",
        "judge:llama3b-equiv@0.2": "errverif-math7b/epezq4d8",
        "judge:llama3b-equiv@0.3": "errverif-math7b/z3magih5",
        "judge:llama3b-equiv@0.7": "errverif-math7b/2ayfynpr",
        "judge:llama3b-equiv@0.9": "errverif-math7b/6ditwrui",
        "judge:llama3b-nogold": "errverif-math7b-v3/2pvdsip6",
        "judge:llama3b-nogold@0.1": "errverif-math7b/6mmew4hh",
        "judge:llama3b-nogold@0.2": "errverif-math7b/yc19p0o1",
        "judge:llama3b-nogold@0.3": "errverif-math7b-v3/099xhype",
        "judge:llama3b-nogold@0.7": "errverif-math7b/9k2yqoup",
        "judge:llama3b-nogold@0.9": "errverif-math7b/cln0i6wy",
        "judge:llama3b-nogold_work": "errverif-math7b-v3/ncv4yap3",
        "judge:llama3b-nogold_work@0.1": "errverif-math7b/nr4nmx0g",
        "judge:llama3b-nogold_work@0.2": "errverif-math7b/y11y1juj",
        "judge:llama3b-nogold_work@0.3": "errverif-math7b/n9w8muws",
        "judge:llama3b-nogold_work@0.7": "errverif-math7b/79mghpj1",
        "judge:llama3b-nogold_work@0.9": "errverif-math7b/vskehjqi",
        "judge:llama8b-equiv": "errverif-math7b-v3/heejp8cq",
        "judge:llama8b-equiv@0.1": "errverif-math7b-v3/gm2z41rg",
        "judge:llama8b-equiv@0.2": "errverif-math7b-v3/z8unb8ho",
        "judge:llama8b-equiv@0.3": "errverif-math7b-v3/r7nlsy66",
        "judge:llama8b-equiv@0.7": "errverif-math7b/gjcxag92",
        "judge:llama8b-equiv@0.9": "errverif-math7b/qlibrhi0",
        "judge:llama8b-nogold": "errverif-math7b-v3/5ki9mbbg",
        "judge:llama8b-nogold@0.1": "errverif-math7b/uzty7af5",
        "judge:llama8b-nogold@0.2": "errverif-math7b/nhuowwef",
        "judge:llama8b-nogold@0.3": "errverif-math7b/p9okmsc4",
        "judge:llama8b-nogold@0.7": "errverif-math7b-v3/nhyxdoav",
        "judge:llama8b-nogold@0.9": "errverif-math7b/e8rzkhuc",
        "judge:llama8b-nogold_work": "errverif-math7b-v3/fb5kblze",
        "judge:llama8b-nogold_work@0.1": "errverif-math7b/klzh72z3",
        "judge:llama8b-nogold_work@0.2": "errverif-math7b/11ibp4hv",
        "judge:llama8b-nogold_work@0.3": "errverif-math7b/hcal1i1j",
        "judge:llama8b-nogold_work@0.7": "errverif-math7b-v3/80x7rs37",
        "judge:llama8b-nogold_work@0.9": "errverif-math7b/5rc5r964",
        "judge:qwen05b-equiv": "errverif-math7b-v3/l0tt6p7p",
        "judge:qwen05b-equiv@0.1": "errverif-math7b/wbfka458",
        "judge:qwen05b-equiv@0.2": "errverif-math7b/1pt1at5c",
        "judge:qwen05b-equiv@0.3": "errverif-math7b/pbxgnq4w",
        "judge:qwen05b-equiv@0.7": "errverif-math7b/64xcztx8",
        "judge:qwen05b-equiv@0.9": "errverif-math7b/vmwwskl9",
        "judge:qwen05b-nogold": "errverif-math7b-v3/t0uk1a6w",
        "judge:qwen05b-nogold@0.1": "errverif-math7b/no4349rq",
        "judge:qwen05b-nogold@0.2": "errverif-math7b/1twnpo0f",
        "judge:qwen05b-nogold@0.3": "errverif-math7b/z2v1w2do",
        "judge:qwen05b-nogold@0.7": "errverif-math7b/1lg75mcu",
        "judge:qwen05b-nogold@0.9": "errverif-math7b/7po7dbke",
        "judge:qwen05b-nogold_work": "errverif-math7b-v3/ntqg43m8",
        "judge:qwen05b-nogold_work@0.1": "errverif-math7b/qdv68ruz",
        "judge:qwen05b-nogold_work@0.2": "errverif-math7b/niqa7foh",
        "judge:qwen05b-nogold_work@0.3": "errverif-math7b-v3/v6j4vtp0",
        "judge:qwen05b-nogold_work@0.7": "errverif-math7b/huu6uibb",
        "judge:qwen05b-nogold_work@0.9": "errverif-math7b/plqjy1yf",
        "judge:qwen15b-equiv": "errverif-math7b-v3/2nsl3159",
        "judge:qwen15b-equiv@0.1": "errverif-math7b-v3/6h5pn94u",
        "judge:qwen15b-equiv@0.2": "errverif-math7b/yn149lhf",
        "judge:qwen15b-equiv@0.3": "errverif-math7b/60qwis5j",
        "judge:qwen15b-equiv@0.7": "errverif-math7b/kfuwtmlg",
        "judge:qwen15b-equiv@0.9": "errverif-math7b/qxta9udq",
        "judge:qwen15b-nogold": "errverif-math7b-v3/5sk1w7f3",
        "judge:qwen15b-nogold@0.1": "errverif-math7b/fi8lpbr5",
        "judge:qwen15b-nogold@0.2": "errverif-math7b/rs2gmqnt",
        "judge:qwen15b-nogold@0.3": "errverif-math7b/nurl3n59",
        "judge:qwen15b-nogold@0.7": "errverif-math7b-v3/2wfod0a2",
        "judge:qwen15b-nogold@0.9": "errverif-math7b/q4vj2fp5",
        "judge:qwen15b-nogold_work": "errverif-math7b-v3/vk70w9cv",
        "judge:qwen15b-nogold_work@0.1": "errverif-math7b-v3/9rrhugyh",
        "judge:qwen15b-nogold_work@0.2": "errverif-math7b/c8xxk7f2",
        "judge:qwen15b-nogold_work@0.3": "errverif-math7b/d51b5pqm",
        "judge:qwen15b-nogold_work@0.7": "errverif-math7b/84pyb8wr",
        "judge:qwen15b-nogold_work@0.9": "errverif-math7b/7gvnasav",
        "judge:qwen3b-equiv": "errverif-math7b-v3/p8oh6f24",
        "judge:qwen3b-equiv@0.1": "errverif-math7b-v3/m6o0fned",
        "judge:qwen3b-equiv@0.2": "errverif-math7b/6xp3qutp",
        "judge:qwen3b-equiv@0.3": "errverif-math7b/vrb7pbuq",
        "judge:qwen3b-equiv@0.7": "errverif-math7b/na05p5x4",
        "judge:qwen3b-equiv@0.9": "errverif-math7b/4ea6h4aj",
        "judge:qwen3b-nogold": "errverif-math7b-v3/7461790z",
        "judge:qwen3b-nogold@0.1": "errverif-math7b/a9s46vs2",
        "judge:qwen3b-nogold@0.2": "errverif-math7b/k5yxslvp",
        "judge:qwen3b-nogold@0.3": "errverif-math7b/l1iyevai",
        "judge:qwen3b-nogold@0.7": "errverif-math7b/m633bvrl",
        "judge:qwen3b-nogold@0.9": "errverif-math7b-v3/wr9zo5xr",
        "judge:qwen3b-nogold_work": "errverif-math7b-v3/gx4ikggi",
        "judge:qwen3b-nogold_work@0.1": "errverif-math7b/27l60935",
        "judge:qwen3b-nogold_work@0.2": "errverif-math7b/n8gmb2k6",
        "judge:qwen3b-nogold_work@0.3": "errverif-math7b/z6kl1r5x",
        "judge:qwen3b-nogold_work@0.7": "errverif-math7b/5dcj2472",
        "judge:qwen3b-nogold_work@0.9": "errverif-math7b/s8i99g9v",
        "judge:qwen7b-equiv": "errverif-math7b-v3/j8ciq6fb",
        "judge:qwen7b-equiv@0.1": "errverif-math7b-v3/0r92ks7h",
        "judge:qwen7b-equiv@0.2": "errverif-math7b-v3/jrbdytyv",
        "judge:qwen7b-equiv@0.3": "errverif-math7b/z8oy8fhl",
        "judge:qwen7b-equiv@0.7": "errverif-math7b/oxtquj0k",
        "judge:qwen7b-equiv@0.9": "errverif-math7b-v3/ihi5a9qm",
        "judge:qwen7b-nogold": "errverif-math7b-v3/paaos2dn",
        "judge:qwen7b-nogold@0.1": "errverif-math7b/2drmzh9g",
        "judge:qwen7b-nogold@0.2": "errverif-math7b/5hzqlq3f",
        "judge:qwen7b-nogold@0.3": "errverif-math7b/v6npi5a2",
        "judge:qwen7b-nogold@0.7": "errverif-math7b/ywrwkzjj",
        "judge:qwen7b-nogold@0.9": "errverif-math7b-v3/e373warp",
        "judge:qwen7b-nogold_work": "errverif-math7b-v3/xpyh4vyg",
        "judge:qwen7b-nogold_work@0.1": "errverif-math7b-v3/ktq801xj",
        "judge:qwen7b-nogold_work@0.2": "errverif-math7b/6o11ligj",
        "judge:qwen7b-nogold_work@0.3": "errverif-math7b/ythjr89m",
        "judge:qwen7b-nogold_work@0.7": "errverif-math7b/vt392yu3",
        "judge:qwen7b-nogold_work@0.9": "errverif-math7b/bcgfxvwn",
    },
    "mbpp_qwen25_coder_1_5b": {
        "judge:gemma12b-equiv@0.7": "errverif-mbpp-coder15b/3p3hwdap",
        "judge:gemma12b-nogold": "errverif-mbpp-coder15b/lzesnjck",
        "judge:gemma12b-nogold_work": "errverif-mbpp-coder15b/rsvprz7c",
        "judge:llama3b-equiv": "errverif-mbpp-coder15b/tqvsd3ba",
        "judge:llama3b-nogold@0.7": "errverif-mbpp-coder15b/fzq1hn87",
        "judge:llama3b-nogold_work@0.1": "errverif-mbpp-coder15b/0x521ocr",
        "judge:llama8b-equiv@0.7": "errverif-mbpp-coder15b/qsx7dy06",
        "judge:llama8b-nogold@0.1": "errverif-mbpp-coder15b/ipvr5lsu",
        "judge:llama8b-nogold_work@0.2": "errverif-mbpp-coder15b/66t5k9fc",
        "judge:qwen05b-equiv@0.9": "errverif-mbpp-coder15b/j8pkqrlv",
        "judge:qwen05b-nogold@0.9": "errverif-mbpp-coder15b/ddvageu5",
        "judge:qwen05b-nogold_work@0.2": "errverif-mbpp-coder15b/3l7vnxtg",
        "judge:qwen15b-equiv@0.3": "errverif-mbpp-coder15b/t0i8vlrs",
        "judge:qwen15b-nogold@0.2": "errverif-mbpp-coder15b/0vhkdm17",
        "judge:qwen15b-nogold_work": "errverif-mbpp-coder15b/19q3qgod",
        "judge:qwen3b-equiv@0.3": "errverif-mbpp-coder15b/otlfy3jr",
        "judge:qwen3b-nogold": "errverif-mbpp-coder15b/p9o9uyz6",
        "judge:qwen3b-nogold_work@0.3": "errverif-mbpp-coder15b/agu0tmba",
        "judge:qwen7b-equiv@0.1": "errverif-mbpp-coder15b/xmddsk1s",
        "judge:qwen7b-nogold@0.7": "errverif-mbpp-coder15b/m56paa5c",
        "judge:qwen7b-nogold_work": "errverif-mbpp-coder15b/ptxokuvn",
    },
    "mbpp_qwen25_coder_7b": {
        "judge:gemma12b-equiv@0.7": "errverif-mbpp-coder7b/cbnzcick",
        "judge:gemma12b-nogold@0.3": "errverif-mbpp-coder7b/1scat0ke",
        "judge:gemma12b-nogold_work@0.9": "errverif-mbpp-coder7b/wtwvwrgm",
        "judge:llama3b-equiv@0.9": "errverif-mbpp-coder7b/gg66ij40",
        "judge:llama3b-nogold@0.7": "errverif-mbpp-coder7b/1u3b0v8u",
        "judge:llama3b-nogold_work@0.1": "errverif-mbpp-coder7b/ndox41mm",
        "judge:llama8b-equiv@0.2": "errverif-mbpp-coder7b/lmvi6htv",
        "judge:llama8b-nogold@0.3": "errverif-mbpp-coder7b/ywe9y3c6",
        "judge:llama8b-nogold_work@0.9": "errverif-mbpp-coder7b/tqact88m",
        "judge:qwen05b-equiv@0.3": "errverif-mbpp-coder7b/ulnqmrn9",
        "judge:qwen05b-nogold@0.1": "errverif-mbpp-coder7b/ch2a03vo",
        "judge:qwen05b-nogold_work@0.9": "errverif-mbpp-coder7b/1kimcttj",
        "judge:qwen15b-equiv@0.3": "errverif-mbpp-coder7b/zzhf9ha1",
        "judge:qwen15b-nogold@0.1": "errverif-mbpp-coder7b/fr0b055v",
        "judge:qwen15b-nogold_work@0.9": "errverif-mbpp-coder7b/ljq8id0a",
        "judge:qwen3b-equiv@0.7": "errverif-mbpp-coder7b/jwehny9p",
        "judge:qwen3b-nogold@0.3": "errverif-mbpp-coder7b/wvy5eohi",
        "judge:qwen3b-nogold_work": "errverif-mbpp-coder7b/lamxlm1r",
        "judge:qwen7b-equiv@0.9": "errverif-mbpp-coder7b/42wzxlg5",
        "judge:qwen7b-nogold@0.1": "errverif-mbpp-coder7b/d7oc2foy",
        "judge:qwen7b-nogold_work@0.9": "errverif-mbpp-coder7b/k2uzjc4m",
    },
}

# the validation oracle each MATH cell logs; y_step is the step of its last logged value.
# The MBPP+ cells have none: their oracle is graded offline into results/rollout_oracle/
VAL_ORACLE = "val-aux/math/oracle/mean@8"
VAL_NOISY = "val-aux/math/noisy/mean@8"
# one row per training step: the reward of the run's own verifier, the gradient norm verl logs
# before clipping, and the completion length
TRAIN_KEYS = {"reward": "critic/score/mean", "grad_norm": "actor/grad_norm",
              "response_length": "response_length/mean",
              "response_clip_ratio": "response_length/clip_ratio"}
# the verl settings that shape the objective or the sampled distribution (tab:config)
SETTINGS = {
    "model": "actor_rollout_ref.model.path",
    "optimizer": "actor_rollout_ref.actor.optim.optimizer",
    "lr": "actor_rollout_ref.actor.optim.lr",
    "lr_scheduler": "actor_rollout_ref.actor.optim.lr_scheduler_type",
    "warmup": "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
    "weight_decay": "actor_rollout_ref.actor.optim.weight_decay",
    "grad_clip": "actor_rollout_ref.actor.optim.clip_grad",
    "adv_estimator": "algorithm.adv_estimator",
    "norm_adv_by_std": "algorithm.norm_adv_by_std_in_grpo",
    "loss_agg_mode": "actor_rollout_ref.actor.loss_agg_mode",
    "loss_scale_factor": "actor_rollout_ref.actor.loss_scale_factor",
    "entropy_coeff": "actor_rollout_ref.actor.entropy_coeff",
    "use_kl_loss": "actor_rollout_ref.actor.use_kl_loss",
    "use_kl_in_reward": "algorithm.use_kl_in_reward",
    "ppo_epochs": "actor_rollout_ref.actor.ppo_epochs",
    "mini_batch": "actor_rollout_ref.actor.ppo_mini_batch_size",
    "batch": "data.train_batch_size",
    "group_size": "actor_rollout_ref.rollout.n",
    "temperature": "actor_rollout_ref.rollout.temperature",
    "top_p": "actor_rollout_ref.rollout.top_p",
    "top_k": "actor_rollout_ref.rollout.top_k",
    "max_response": "data.max_response_length",
    "steps": "trainer.total_training_steps",
    "test_freq": "trainer.test_freq",
    "val_n": "actor_rollout_ref.rollout.val_kwargs.n",
    "val_temperature": "actor_rollout_ref.rollout.val_kwargs.temperature",
    "data_seed": "data.seed",
    "chat_template": "data.apply_chat_template_kwargs.chat_template",
    "train_gpus": "trainer.n_gpus_per_node",
}
# what the late_log values were read at: the trainer's final validation at the end of the budget
LATE_LOG_STEP = {"math_qwen25_1_5b": 300}

# Runs whose TRAINING finished but whose W&B logger died before the last validation. 
# The step-300 value is read from the trainer.
LATE_LOG = {
    "math_qwen25_1_5b": {
        "judge:qwen15b-nogold_work@0.7": 0.2041,
        "judge:qwen3b-equiv@0.2": 0.2617,
        "judge:qwen3b-nogold_work@0.3": 0.3330,
    },
}

WANTED = ("oracle", "fp", "noisy", "acc")

def final_metrics(summary) -> dict:
    """Every val-aux/<task>/<metric>/... value W&B holds for this run, flattened."""
    out = {}
    for k in list(summary.keys()):
        m = re.match(r"val-aux/(\w+)/(\w+)/(.+)$", k)
        if m and m.group(2) in WANTED:
            try: out[f"{m.group(2)}/{m.group(3)}"] = float(summary[k])
            except (TypeError, ValueError): pass
    return out


def config_value(cfg: dict, path: str):
    for k in path.split("."):
        cfg = cfg.get(k) if isinstance(cfg, dict) else None
    return cfg


def training_curve(run) -> list[list]:
    """[step, *TRAIN_KEYS] per training step. """
    rows = ([h["_step"], *(h[k] for k in TRAIN_KEYS.values())]
            for h in run.scan_history(keys=["_step", *TRAIN_KEYS.values()]))
    return [row for row in rows if any(x is not None for x in row[1:])]


def fetch(api, entity, cell, arm, ref) -> tuple[dict, dict]:
    """One run: its final validation metrics, the step they were measured at, and its validation curve (oracle and the verifier's reward, per validation step). Then its settings and its training curve (TRAIN_KEYS, per training step)."""
    proj, _, rid = ref.partition("/")
    r = api.run(f"{entity}/{proj}/{rid}")
    train = {"arm": arm, "id": rid, "project": proj,
             "settings": {k: config_value(r.config, p) for k, p in SETTINGS.items()},
             "curve": training_curve(r)}
    final = final_metrics(r.summary)
    row = {"arm": arm, "run": r.name, "id": rid, "project": proj,
           "state": r.state, "steps": r.summary.get("_step"), "final": final}
    if "oracle/mean@8" in final:
        oracle = {h["_step"]: h[VAL_ORACLE] for h in r.scan_history(keys=["_step", VAL_ORACLE])
                  if h.get(VAL_ORACLE) is not None}
        noisy = {h["_step"]: h[VAL_NOISY] for h in r.scan_history(keys=["_step", VAL_NOISY])
                 if h.get(VAL_NOISY) is not None}
        row["val_curve"] = [[s, oracle[s], noisy.get(s)] for s in sorted(oracle)]
        row["y_step"] = max(oracle) if oracle else None
    late = LATE_LOG.get(cell, {}).get(arm) if ref == RUNS.get(cell, {}).get(arm) else None
    if late is not None:
        row["oracle_from_trainer_log"] = True
        row["wandb_oracle_at_last_logged_step"] = final.get("oracle/mean@8")
        row["wandb_last_validation_step"] = row.get("y_step")
        final["oracle/mean@8"] = late
        row["y_step"] = LATE_LOG_STEP[cell]
    return row, train


def dump_runs(doc: dict) -> str:
    """Indented JSON with one run per line, so a long curve stays on one line."""
    head = json.dumps({k: v for k, v in doc.items() if k != "runs"}, indent=2)[:-2]
    runs = ",\n".join("    " + json.dumps(r) for r in doc["runs"])
    return f'{head},\n  "runs": [\n{runs}\n  ]\n}}\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default=None)
    ap.add_argument("--out", default="results/val_wandb")
    ap.add_argument("--train-out", default="results/train_wandb")
    ap.add_argument("--pins", default=None, help="json cell -> {arm: project/id}, instead of RUNS")
    a = ap.parse_args()

    import wandb
    from concurrent.futures import ThreadPoolExecutor
    api = wandb.Api(timeout=120)
    entity = api.default_entity
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = Path(a.train_out); train_dir.mkdir(parents=True, exist_ok=True)

    pinned = json.loads(Path(a.pins).read_text()) if a.pins else RUNS
    for cell, arms in pinned.items():
        if a.cell and cell != a.cell:
            continue
        items = sorted(arms.items())

        def one(item):
            try:
                return fetch(api, entity, cell, *item)
            except Exception as e:                     # an unresolved run must not pass silently
                return {"arm": item[0], "error": f"{type(e).__name__}: {str(e)[:120]}"}

        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(one, items))
        bad = [g for g in got if isinstance(g, dict)]
        if bad:
            raise SystemExit(f"{cell}: {len(bad)} pinned run(s) did not resolve: {bad}")
        rows = [row for row, _ in got]
        trains = [train for _, train in got]
        n_ok = sum(1 for x in rows if "oracle/mean@8" in x["final"])
        doc = {"cell": cell, "entity": entity,
               "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "source": "wandb run.summary (final validation values) + history (val_curve, y_step), pinned run ids",
               "n_arms": len(arms), "n_with_final_oracle": n_ok,
               "runs": rows}
        p = out_dir / f"{cell}.json"
        p.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"  {cell:28} {len(rows):>3}/{len(arms)} run(s), {n_ok} with final oracle -> {p}", flush=True)
        t = train_dir / f"{cell}.json"
        t.write_text(dump_runs({"cell": cell, "entity": entity,
                                "source": "wandb run.config (settings) + history (curve, one row "
                                          "per training step), pinned run ids",
                                "settings": SETTINGS, "curve": ["step", *TRAIN_KEYS],
                                "runs": trains}))
        print(f"  {cell:28} settings and training curves -> {t}", flush=True)


if __name__ == "__main__":
    main()

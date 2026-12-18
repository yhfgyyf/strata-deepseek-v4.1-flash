#!/usr/bin/env python3
"""Create native-loader proofs after full SHA verification of the approved GGUFs."""
import argparse
import hashlib
from pathlib import Path
import re
import time

EXPECTED = {
    "main": "11f46543370256ef616b6e458b6950e148625b5f8b7545173d124445d3393c53",
    "draft": "d5de12076cac2378cf8cdbf0853d8e0afb0a0cd06e6ef2829d0aceee69ff94a9",
    "vision": "bd8a7593fc3721fad8ef84689beeb65437cd7a75326f005d6f741521a872d09e",
}
SIDECARS_1017 = {
    "draft": "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a",
    "vision": "9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9",
}
IQ3XXS_SHA256 = [
    "0c2a2031bd93ebd60aa6a4f3912775ba3990b5f39b24c6edf9ea029d2f387a28",
    "aa7827cc3c88958f4bc4134fab2c2d63dff1e53f947f76cbb34ce429205d551c",
    "7e5bc7c88e2bbcdadafcf672a1959581aeb2f2b23732ffd77823a756151a4e76",
    "a6b33c1cc73bbd2a54617f0714c5144ee8ee6d6403ceea49628633a7a2be21de",
    "5e392a945c534eb439279bbb638e7ea47e5a1cfca620b96c3fd47da87d5923a8",
    "e1b4a74844e637d8b15c94c30757e2359f81f287824c421e8b5b746b010e030e",
    "9d21807ac1a40cd1635634c14135b5acca1c8b855dae228170361602c7de560b",
]


Q2K_XL_SHA256 = [
    "0c2a2031bd93ebd60aa6a4f3912775ba3990b5f39b24c6edf9ea029d2f387a28",
    "605972fece1b43277b9ff86a2cd79c9002ff424caefc507f20b6ccd47ae4ab39",
    "1cb58786245bd8c38478174eecc648b12691bb79c2bb2f446c135ab00263580e",
    "7b753295dd32534dfea52b2e9b5c4741b8007a955e38702ee37034271df7526e",
    "336be674937fe29683e7aeee7c6af32f896b864931a6c916907b78e0f3692de4",
    "192694fb09612e1200cce9ae35f3645ad39cf8aa43e94417070af9c4f4ecb43b",
    "a653c5309b7c74a6c41580aaa8c2d2bbdae0342253bca2cd3fc9e69d05f3d0eb",
]


GSQ_RCO_SHA256 = [
    "4c65307992ab586c527ca1f6f64062aa96a33b23c02b7fed103f45f75e854798",
    "933461a974fcccee741bf2f9798201e72ab4aa3f8a952be56f849896ca6ea30e",
    "bbf91fa346a85ebaf32dd4fd5c456b534d780d381e54f46ac90783a481373240",
    "e5b2f8781fab688cd4bc3bc7a69651b5dbb90ed94965657c6bead8bb4774f3cf",
    "eb19f30d368d393784e1fc54fdfaffc427ebb2110bf3762fdf5a8fbb9a2d740a",
]
GSQ_ENGRAM_FILE = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
GSQ_PLE_SHA256 = [
    "0182a2a1f42d319a0dbc6e34aa82a063880c069fe3aafbbea86018f386e64e5f",
    "5c88039fa640460a9fc3465a6dfcd162a4083dd738d55e5b52e025be14555a08",
    "0fddebfd05f0a36cfd107ba5dfd2547e64df61adbab39560a5a5f5521ca099a5",
    "c577a43c6e6e615838a1655a0b162541edeac6f36542f08c4a9593a70dcaf500",
    "851d8605bf504962054d17ea8a0d9e2e0a228d085d396bd865a4de9f16d90fbd",
    "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
]
# AtomicChat IQ2_XS at b8bca19979431f96126ceac8cbe0ee7160a28f8a.
GSQ_UNCENSORED_SHARD4_SHA256 = "18305a5afbf8087e1f88a9f2978cc74650357f482629d346349ed374cb7c8451"
# AtomicChat 1214 Uncensored IQ2_XS (7-shard PLE) at e16033bb865f15aa492b7ab4a8d97c23ed5d88a3.
GSQ_1214_UNCENSORED_SHA256 = [
    "5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa",
    "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84",
    "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93",
    "5ed8039e0d981727731e417130c085fda9417e2a9b532cf5196f514b101af30d",
    "9bad3325918997991598b67483e225a7f2d2fedf3dde526aaad1505c7372b805",
    "2f6c5fcc35608e2f1589746d87f60aa27820a12433beeb08e46ad3f70ea709cc",
    "0ed2ca84572b5dfa27ae46d089b3c70d6ec94ac556963da5f58fd04ccc3df8d8",
]
SIDECARS_1214 = {
    "draft": "d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c",
    "vision": "f64f55130b490ef480df81e86a6cfcdc03e644e0213168428633bc1cca7d1437",
}


def approved_files(paths, main_q2_k_xl=False, sidecars_1017=False, main_gsq_rco=False,
                   main_gsq_rco_uncensored=False, main_gsq_rco_1214_uncensored=False):
    if main_gsq_rco_uncensored:
        main_gsq_rco = True
    if sum(bool(x) for x in (main_q2_k_xl, main_gsq_rco, main_gsq_rco_1214_uncensored)) > 1:
        raise ValueError("choose one main model variant")
    result = []
    sidecars = SIDECARS_1214 if main_gsq_rco_1214_uncensored else (SIDECARS_1017 if sidecars_1017 or main_gsq_rco else {})
    expected = {**EXPECTED, **sidecars}
    for kind, path in paths.items():
        if not path:
            continue
        match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name)
        if kind == "main" and main_gsq_rco_1214_uncensored:
            if not match or int(match[3]) != 7 or not 1 <= int(match[2]) <= 7:
                raise ValueError("GSQ-RCO 1214 requires seven main shards")
            result.extend(
                ("main." + str(i), path.with_name(f"{match[1]}-{i:05d}-of-00007.gguf"), digest)
                for i, digest in enumerate(GSQ_1214_UNCENSORED_SHA256, 1))
        elif kind == "main" and main_gsq_rco:
            if match and int(match[3]) == 6 and 1 <= int(match[2]) <= 6 and not main_gsq_rco_uncensored:
                result.extend(
                    ("main." + str(i), path.with_name(f"{match[1]}-{i:05d}-of-00006.gguf"), digest)
                    for i, digest in enumerate(GSQ_PLE_SHA256, 1))
                continue
            if not match or int(match[3]) != 4 or not 1 <= int(match[2]) <= 4:
                raise ValueError("GSQ-RCO requires four main shards and external Engram")
            digests = list(GSQ_RCO_SHA256)
            if main_gsq_rco_uncensored:
                digests[3] = GSQ_UNCENSORED_SHARD4_SHA256
            result.extend(
                ("main." + str(i), path.with_name(f"{match[1]}-{i:05d}-of-00004.gguf"), digest)
                for i, digest in enumerate(digests[:4], 1))
            result.append(("engram", path.with_name(GSQ_ENGRAM_FILE), GSQ_RCO_SHA256[4]))
        elif kind == "main" and match:
            if int(match[3]) != 7 or not 1 <= int(match[2]) <= 7:
                raise ValueError("unapproved DeepSeek main shard count")
            result.extend(
                ("main." + str(i), path.with_name(f"{match[1]}-{i:05d}-of-00007.gguf"), digest)
                for i, digest in enumerate(Q2K_XL_SHA256 if main_q2_k_xl else IQ3XXS_SHA256, 1))
        else:
            result.append((kind, path, expected[kind]))
    # Refuse an incomplete download before spending time hashing any other shard.
    for _, path, _ in result:
        if not path.is_file():
            raise FileNotFoundError(path)
    return result


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def verify(paths, output, main_q2_k_xl=False, sidecars_1017=False, main_gsq_rco=False,
           main_gsq_rco_uncensored=False, main_gsq_rco_1214_uncensored=False):
    records = []
    for kind, path, expected in approved_files(paths, main_q2_k_xl, sidecars_1017, main_gsq_rco,
                                              main_gsq_rco_uncensored, main_gsq_rco_1214_uncensored):
        before = identity(path)
        digest = hashlib.sha256()
        started = time.monotonic()
        with path.open("rb") as stream:
            while block := stream.read(16 << 20):
                digest.update(block)
        if identity(path) != before or digest.hexdigest() != expected:
            raise ValueError(kind + " full SHA-256 failed; no new proof was written")
        records.append(" ".join([kind, digest.hexdigest(), *(str(x) for x in before)]))
        print(kind, "passed", "seconds", round(time.monotonic() - started, 2), flush=True)
    if not records:
        raise ValueError("at least one GGUF is required")
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x") as stream:
        stream.write("STRATA_DSV41_SHA256_V1\n" + "\n".join(records) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in EXPECTED:
        parser.add_argument("--" + kind, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quantized-draft", action="store_true",
                        help="verify the tested Q2_K/Q4 DSpark derivative instead of the original draft")
    parser.add_argument("--sidecars-1017", action="store_true",
                        help="verify the 1017 Q8_0 DSpark and BF16 vision checkpoint")
    parser.add_argument("--main-q2-k-xl", action="store_true", help="verify the approved 1017 UD-Q2_K_XL seven-shard checkpoint")
    parser.add_argument("--main-gsq-rco", action="store_true", help="verify the approved 1017 GSQ-RCO IQ2_XS four-shard checkpoint and its external Engram")
    parser.add_argument("--main-gsq-rco-uncensored", action="store_true",
                        help="verify the approved AtomicChat IQ2_XS checkpoint and shared Engram; use the output as explicit integrity config")
    parser.add_argument("--main-gsq-rco-1214-uncensored", action="store_true",
                        help="verify the approved AtomicChat 1214 Uncensored IQ2_XS seven-shard PLE checkpoint and 1214 sidecars")
    args = parser.parse_args()
    if args.quantized_draft:
        if args.main_gsq_rco or args.main_gsq_rco_uncensored or args.main_gsq_rco_1214_uncensored:
            parser.error("GSQ-RCO requires the matching draft model")
        if not args.draft:
            parser.error("--quantized-draft requires --draft")
        EXPECTED["draft"] = "9269e73cbd04c493d2510d3513da85429441949f6f10ed8130392ae0de2a949b"
    if args.sidecars_1017:
        if args.quantized_draft or args.main_gsq_rco_1214_uncensored:
            parser.error("--sidecars-1017 conflicts with --quantized-draft and --main-gsq-rco-1214-uncensored")
        EXPECTED["draft"] = "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a"
        EXPECTED["vision"] = "9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9"
    verify({kind: getattr(args, kind) for kind in EXPECTED}, args.output, args.main_q2_k_xl,
           args.sidecars_1017, args.main_gsq_rco, args.main_gsq_rco_uncensored, args.main_gsq_rco_1214_uncensored)

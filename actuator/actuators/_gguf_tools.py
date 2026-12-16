"""llama.cpp's GGUF export tools: the pins, where they are, the one install of them, and the
check that comes before every use of them.

Pure Python stdlib (zero third-party imports) so ``actuator export --gguf`` works out of the box
after ``pip install "actuator-train[cuda]"`` or ``pip install "actuator-train[mlx]"`` without
requiring a cloned repository or a second virtual environment: an export that needs them and
finds none fetches them here (:func:`ensure_tools`), the app's Training Engine add-on installs
them the same way when the engine is installed (``actuator.engine.install_tools``), and so does
``scripts/install.sh``, which runs this module (``python -m actuator.actuators._gguf_tools``),
so the pins and hashes below are their only copy.

The tools are two folders beside each other: ``bin``, the release's prebuilt programs
(``llama-quantize``, ``llama-imatrix``, ``llama-perplexity``, ``llama-bench``) with their
libraries, and ``convert``, the converter (``convert_hf_to_gguf.py``, the ``conversion`` package
it is split into, and ``gguf-py``). Each is pinned file by file (:data:`_BINARIES`,
:data:`_CONVERTER`), and a folder counts as installed only while it holds exactly those files with
those hashes (:func:`_mismatch`), whoever put it there and whenever: a download is checked before
it is put in place (the archive against the SHA-256 its release publishes, each converter file
against its git blob hash at the pinned commit), and both folders are checked again each time an
export is about to run them, so a copy left by an older Actuator or another installer, or changed
since, is replaced by a fresh checked download, and never run. Nothing else in a folder is allowed
either: the release's programs load every ``libggml-cpu-*`` library beside them, and the
converter's own folder comes first on its import path.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import inspect
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "LLAMA_CPP",
    "LLAMA_CPP_COMMIT",
    "download_size",
    "ensure_tools",
    "locate_tools",
    "offline",
    "tools_published",
    "unpublished",
]

LLAMA_CPP = "b13267"
LLAMA_CPP_COMMIT = "fe1563f36b91a9c99b99e1a347e43edde8e5f880"
"""llama.cpp release b13267, commit fe1563f (supporting deepseek41, qwen4exp fused tensors,
and modern ggml quant types). Its converter runs under
Actuator's own Python because llama.cpp's requirements pin transformers 4.57.6, which cannot read
the tokenizer files transformers 5 writes, and ``[trl]`` installs everything the converter imports."""

_ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("Darwin", "arm64"): (
        f"llama-{LLAMA_CPP}-bin-macos-arm64.tar.gz",
        "8823f4d9c70b8e69e51c86d361a7050bfa9a2b04d5ea2565f43e1757c8833a47",
    ),
    ("Linux", "x86_64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz",
        "a90ce9079e39e85fda069ed8241b199837eccc8d5f6462f3a6ad73376cc55440",
    ),
    ("Linux", "aarch64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-arm64.tar.gz",
        "c1684fabd2328009d80d86237310ff24ae4dc6baf7ba2ea1f26b4caeb9a6f14c",
    ),
    ("Windows", "amd64"): (
        f"llama-{LLAMA_CPP}-bin-win-cpu-x64.zip",
        "d1ece60cfb215e689e3e75bbfafd9e12f32a063d293e1a8b319710325bc30d01",
    ),
    ("Windows", "arm64"): (
        f"llama-{LLAMA_CPP}-bin-win-cpu-arm64.zip",
        "3bb52429656b302650223064e1a2fd37a00861daa7a3e96389d9d5dd9b210ccb",
    ),
}
"""The release's CPU build for each platform Actuator pins one for (``llama-quantize`` runs on the
CPU, so it is the one for every backend), and the archive's SHA-256 as GitHub publishes it for
the release asset (the release page; the API's ``digest``)."""
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP}"
_RAW = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_CPP_COMMIT}"
_BINARIES: dict[str, str] = {
    f"llama-{LLAMA_CPP}-bin-macos-arm64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
202925d0565efae1b2d7d151320ff9229d70906ebf47b3bde4597fced8ec62c3 87696 ggml-metal-tuning
49328546e556f1e8700ef3b3434524ac5d3ae05dbbfde288bd4616c1ddc79a3e 133024 ggml-rpc-server
64e11e897dd7647d953b52eafaa6d7d789f1a482123dbd85d1b026b9763ed62e 790952 libggml-base.1.2.0.dylib
libggml-base.1.dylib -> libggml-base.1.2.0.dylib
libggml-base.dylib -> libggml-base.1.dylib
4b9151acb5060111cb53a78b0e05ae12f713fb2aeb8f7932072ba4818d1e26bc 58776 libggml-blas.1.2.0.dylib
libggml-blas.1.dylib -> libggml-blas.1.2.0.dylib
libggml-blas.dylib -> libggml-blas.1.dylib
f31da83539d94c34957eec3604c27d8fd35995535ac04bf629bd6b16b7bd78a9 993952 libggml-cpu.1.2.0.dylib
libggml-cpu.1.dylib -> libggml-cpu.1.2.0.dylib
libggml-cpu.dylib -> libggml-cpu.1.dylib
cf2b6f2b60b698bd5a9d7e709857b24d4606525a0c26410058383b1e9c58fb15 6795704 libggml-metal.1.2.0.dylib
libggml-metal.1.dylib -> libggml-metal.1.2.0.dylib
libggml-metal.dylib -> libggml-metal.1.dylib
21fd7cccd50ea60487fabb89ebe2da98bdbcec1b61a2272d0c71879c03e65415 266560 libggml-rpc.1.2.0.dylib
libggml-rpc.1.dylib -> libggml-rpc.1.2.0.dylib
libggml-rpc.dylib -> libggml-rpc.1.dylib
584c41dd68ce78b360f4e979217b1510b4b95624de2374fbec8e8db97d46980d 60016 libggml.1.2.0.dylib
libggml.1.dylib -> libggml.1.2.0.dylib
libggml.dylib -> libggml.1.dylib
1a11ec791513238dc506ee9df6f63c06b294fb92195a952f9b747dd042f95009 56512 libllama-batched-bench-impl.dylib
4acf317bae85c67736a1b5dc22930f9886ee284af21df5e0562effe56866e289 323304 libllama-bench-impl.dylib
cba7930202c999a8d4eb65cec8217953188925d6de61b4049ffc91a043c68cac 255224 libllama-cli-impl.dylib
1e191fa12075917b2f71f7291e82fa2563d9d8af9cac2f625328304e4f337be1 8524984 libllama-common.1.1.1.dylib
libllama-common.1.dylib -> libllama-common.1.1.1.dylib
libllama-common.dylib -> libllama-common.1.dylib
f2d05a3be9ced20c4c0693289dfb0d8697669f2bf15f8a7bfff237f6b9b85c68 123584 libllama-completion-impl.dylib
2ea25582a7173243fd8a7640fae8d3c7730eff507d696c1656ecf2bf906e052f 56352 libllama-fit-params-impl.dylib
54941366a86f0f5400eefa2eb1550dc881d382714fad5f5ae2e31114ac6daea5 156320 libllama-perplexity-impl.dylib
8cf475bf390d6ea22ee2ba9468416a0986cd54e7e18277b221c3a388b3721de0 114912 libllama-quantize-impl.dylib
91d183db7177b05086b00d1f5d40bc73f04eb48a5e70689769f08083a0e19b68 9923480 libllama-server-impl.dylib
68a66059554fad26d6ed55d122496a185b6f28339eb2e4d76ab5e2b9c7029e42 4349088 libllama.1.1.1.dylib
libllama.1.dylib -> libllama.1.1.1.dylib
libllama.dylib -> libllama.1.dylib
c4ce6bd6221eaf0c4b22a61ea83fbcb60b0b0ca2d449067426dbd1f71ffd20cf 2579392 libmtmd.1.1.1.dylib
libmtmd.1.dylib -> libmtmd.1.1.1.dylib
libmtmd.dylib -> libmtmd.1.dylib
af5cddeb0df8e8aa7cd53c44ab2ec8ed99f6554fe7248b6a28ccf17241cf3ecb 184216 llama
d49f122c6d7c422f86b9c36748cf730708b29e44ed786c4b79fd4cfe42c1a517 33488 llama-batched-bench
d0ad093a82549da7b11be00826fdca353ac58d262334ca935fc9c95532c77cf4 33464 llama-bench
7aec4c77839fa012b22c58f291d554aa86b46fdcba0209bc93b9722e66e6ae40 49960 llama-cli
3c190feb33577352ec6035943d9b2efab868ae3369b0fc73796ea8593bce763c 33472 llama-completion
fad246c5a53552471d79bb9b3bb548cb17d9c032b084343180b8ceb7fcd66c46 8350576 llama-connect
521feeef18d43b057c0395519f5582ef0d43ea8e212b7d45207954c665864abe 102232 llama-cvector-generator
c4b63d12c2f12265d239b23c685b2710d3eb5f44604ab838fdf5fc44f63cbb53 99792 llama-export-lora
f3965b06054972a4cd4c8d4272f71e082631ffad2ad5048eb3dfb2e16089b3f0 33472 llama-fit-params
f7f9126b0881654bdb4c9ceab6de40f42e31998fa0c775505b5979ef7e8e567e 35344 llama-gemma3-cli
0265ae67b2a12829b29f85834103744bb50d888da61380aed682689d266e47b1 60000 llama-gguf-split
8780e3981f67813f0e6f538a0b6ed75055c09b4f51838e8ccd9dd7250178c95a 206240 llama-imatrix
9a77293c34faa94ae6955f9b1da3dca9fa55cf09fcd0fff87c96f5ec44b9d547 35344 llama-llava-cli
4baffe08bb410686ee032b1b2ff9a948bbde3fdc014dddf750f36978e3b40589 35344 llama-minicpmv-cli
b26deb1bc75fce3229ff6a8f6d28ff06d2ed3ce935d6f58b836530d1e9004891 103968 llama-mtmd-cli
936051f312fc7e7f9a56718c154387505dc37e69e666c86ddfcf3d8741fb799e 75760 llama-mtmd-debug
b6d2f09bfd5a48c2ad6f40b7ad6d62b6322961bb0ba9f30526a3a1ac2d65e8c3 33472 llama-perplexity
2087fe7e75abf854300b5f791ace1929676d7a4bbac9c8313ad217cc8cf474c9 33472 llama-quantize
9be4a36b2587c0216009b1ed59ac79b1e4dd2e885f326e8aeffac8aa37761d31 35344 llama-qwen2vl-cli
16497ee15bfb2a955d624d25af0d311157a1f6f7385d5194563f3c91825efd85 58864 llama-results
4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6 49984 llama-server
ec5f33e9206a595d4ba32d3c2088e9688b678fac14b3d551d762c27d17a53c7b 58672 llama-tokenize
4472905ba6b3bb4a31a67b66d3b006aa6197bc71c2c3e2e0629694acba4a3e77 61736 llama-tts
""",
    f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
a8a238a73da848562e08256364fe983b143e343beab89585981af2d56c8c9dde 195536 ggml-rpc-server
libggml-base.so -> libggml-base.so.1
libggml-base.so.1 -> libggml-base.so.1.2.0
d56da01368e273145a9f94f7948f23a40e955e308c8e127434a50f83c41c2e72 952064 libggml-base.so.1.2.0
62d1a09859d16a9a59244e552ff676432768c027440410364bb2709e625d0a6f 1494440 libggml-cpu-alderlake.so
59cfd0f39291da58268b3aaf435cacbf5c5c1bba4b656d2c29843c67811882de 1649272 libggml-cpu-cannonlake.so
60e44834bf7072935480502731b090bd332d0df3734edbee380d0e4e310e0aed 1669456 libggml-cpu-cascadelake.so
ce10d11839b417b78e94903bbb0737a599ab9bfd3191c266aede7393a30a786f 1669528 libggml-cpu-cooperlake.so
5c8feb7105c4296df4d367a71e61e41ec56cb2a6d73f51bf6501bdefb4968ee6 1498536 libggml-cpu-haswell.so
3116df8589e83d111b30e374608563b1379683724ae8c93da464a3f18b34fbe6 1669456 libggml-cpu-icelake.so
54a5f778790836b45243d3906befc5635d6f3c2c148ab6e8288398b123492596 1430040 libggml-cpu-ivybridge.so
aa458729170d2c02c7c501a091dc9c2308baa4d4e2f0951751849443266bc270 1425968 libggml-cpu-piledriver.so
db819bc16aa6bc9270f6837e4675b33461fb02500f6dd6db7b4c3297805f0313 1399320 libggml-cpu-sandybridge.so
48e6e1a4ffcdd801c4a0bca09e1b2ad289129564f5147644c009cab629284635 1931728 libggml-cpu-sapphirerapids.so
78d93657664444bf949cf5f86c4accebe61614ffd9f0e71fe896e07b49d88499 1649272 libggml-cpu-skylakex.so
c17999f928b9650dc5a915463489abeae2c4d041be620509b178a3e16582c785 1011056 libggml-cpu-sse42.so
177a198f639eb6506705c645669e1c2ee6da937bc7ebc35216b559b1d502243c 1011176 libggml-cpu-x64.so
c91d5a788759563f1e8cd25add88c9a16b86480d86d789edb68df8faf60df501 1669528 libggml-cpu-zen4.so
7537cefcf169de127ae4cbda4461b3fd03ac52d344639d4c10ffcff61cf4ca1f 339344 libggml-rpc.so
libggml.so -> libggml.so.1
libggml.so.1 -> libggml.so.1.2.0
cfe565e41d23150d9ca766e40f915d1d6e0d8c45bce154ca53a2028dd39c8583 51040 libggml.so.1.2.0
04c043c558cc6dbee6e6df5f515393f159a2221e0cb9bd6ce168b54bb04af329 48904 libllama-batched-bench-impl.so
8abbe9a2979a5ed2c089e236e89b94be87389b65f57c94c97c42127b8712ceee 491032 libllama-bench-impl.so
3f495bcffb87ea9fa36bcdc9952a980a42c3ebf88e6131109595a342ee955956 281232 libllama-cli-impl.so
libllama-common.so -> libllama-common.so.1
libllama-common.so.1 -> libllama-common.so.1.1.1
6d23ecba7c59e956f66f96de6f741087186cdda8571cfb07df0bea7469ae674d 7414920 libllama-common.so.1.1.1
7a798647c754ec4b934c985ffd676a24cc2a7b5d540b52380f8e668902db4904 150832 libllama-completion-impl.so
51a5332e9cd45d9e5d2e8b7138828e24be2e0f94f684d9af5445488185121da8 44304 libllama-fit-params-impl.so
b016f4059b13e19a335663a7542553012914fd7b65bfe735384ac4037bcbc0a6 171912 libllama-perplexity-impl.so
bd7b395d47baa66f75f260ce6da831ff784e718e6752c0a1c7510077989f0e45 107608 libllama-quantize-impl.so
9af7033c7be25e0e969d3f3b9cf845f2279a58325d51fc385992543225e8a7c5 8499880 libllama-server-impl.so
libllama.so -> libllama.so.1
libllama.so.1 -> libllama.so.1.1.1
d3ca28dd8f2eeec6167a3ad92fc13c024fe30da690d45e08532bd7a3e8fd12fa 6159520 libllama.so.1.1.1
libmtmd.so -> libmtmd.so.1
libmtmd.so.1 -> libmtmd.so.1.1.1
d2c38250959946c2f894d155e488ca72b5fc21a9d1e614b787e80698148c469c 3490704 libmtmd.so.1.1.1
2cf559d62e3ef27fb6f198f3cfa3dad1fe01e7a9b135a643a88ea40e24284fc1 156776 llama
3b70e62c5c5cf43c8c436622a845ad4b80c01837d6ba3a10c90e39b219bbd2ab 15976 llama-batched-bench
aac686874ab2050f8b6eb6d74554a6d8c7c83a88f607b6588e78dd6609164bc5 17864 llama-bench
1d59f6415eb55a4ac3a6b5fa6686bffa415e5f53baa769371f2c8271e5c2bd2a 1603752 llama-cli
7119bef261611b26f326f7c4da4dc3fdeb7bb28e2faf1ec392bda7b21215ef52 15968 llama-completion
d4c647c6315f018ff4c0d74dc7cae824b60d8c43234a10bdf42154b70c9a507a 9868336 llama-connect
b2ad073a0c093706e5dfdfe2c9864d199ed921e49ea0383a7d0013e2ad8a81c8 15968 llama-fit-params
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-gemma3-cli
3efc08121306b545b693c66017e1dff81e37bb9917d623bc95c4ad7bd88dd620 48264 llama-gguf-split
2966c9a9297cffc0a8e0cce4deb9afef61198094b68712dbe3f8c5197b05d40b 225384 llama-imatrix
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-llava-cli
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-minicpmv-cli
16f0e6a83cd1fd3823e2cc79b1cc687b4a4b63274c5457d7bdfcc0adcc80b615 101744 llama-mtmd-cli
b01f088d48624bfa8dc02ffc56dcd9d900136695ae75ab56c4a7ff86eed53666 58472 llama-mtmd-debug
1c06240ed8594fd377d655aef2dab0865431e3e779c06638474c96b38e6d74a0 15968 llama-perplexity
88cde4d40863b88fb065e02087746c9beaadbde6687072f522188f6bdc81a833 17864 llama-quantize
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-qwen2vl-cli
b99b513c50a2044a1914d21c9b1c3c32386c4929b558905230d076f2d781d927 54360 llama-results
5f968641f7a1b879996789ea68365c7d7ae5dea12f2fc2479ca7f0a09e9d7ebf 17864 llama-server
f3f045c777e3eb206689eb77ece93b2a0b1d0ad0cef7557a8ced62eb104bdf5b 45168 llama-tokenize
18753dac34334f2b1dc5b7ed1d3240063dfacb470b37ba1584bdd052aa3be43c 55072 llama-tts
""",
    f"llama-{LLAMA_CPP}-bin-ubuntu-arm64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
3e5899aff2f49fc08859b51b5bcf45c1caf06595004668d31652b07404c6b25f 245704 ggml-rpc-server
libggml-base.so -> libggml-base.so.1
libggml-base.so.1 -> libggml-base.so.1.2.0
4a741c1010a8ae88cd3f6c9c3d7bf0357ce396f1d7869393dfc659995c5f96f7 872376 libggml-base.so.1.2.0
970bef42722461c19d6a41302abb3caed0e79a9a2c05084e61b2ce6c061059a8 1070552 libggml-cpu-armv8.0_1.so
ed9a1130b1c98ee3879ac5667d9c2adad4ca14679d1e07fc6f21a2eca82b02e1 1071976 libggml-cpu-armv8.2_1.so
4295fadd7456650ba5ee1f2546a280e76f2e3767588cba408f7433b0f421edc6 1072000 libggml-cpu-armv8.2_2.so
a34309645e87efa606f890652dfc2aac1a6acdb28f1f20f603f83f25114cb87f 1072448 libggml-cpu-armv8.2_3.so
841335c5efc7da80fe9b1c73ff16009f404a469f64d3b4cad91b0c9f8f342c68 1072768 libggml-cpu-armv8.6_1.so
98619bfb21b86748a3030d0e2ecf0a9b17da8663b1d31076bca02ed6511fa74f 1072768 libggml-cpu-armv8.6_2.so
7ec0a5a6012b3a121038d695815d648ac7b33d2e70dd8d695efed02fc90e6a02 1138352 libggml-cpu-armv9.2_1.so
f218a6cb8abab68b82c01c40a16279f15071ab4cb0ae786e3ac3b6d4723519de 1138352 libggml-cpu-armv9.2_2.so
35040be33f99d7eaeaeec9518c90fed8db1a6bdb00a175fd38ff4bbbef826a86 339960 libggml-rpc.so
libggml.so -> libggml.so.1
libggml.so.1 -> libggml.so.1.2.0
16f64936d6fa72f0d045c35dc090377631b69c045f81552c1d24f73c24fc178c 77528 libggml.so.1.2.0
5c3e1d645f680a40125ba201d64f37fea0bc6ee4c5e905d47b45a1831f56b14d 74368 libllama-batched-bench-impl.so
7b03eda46f483b9136346f5b25a53cdff16bbffc823ddfec0734e13afe139c64 469912 libllama-bench-impl.so
2c54206570f35342b6581a5d7d9c09558a8f3c6b48b33de9e68e21f0a65aaa59 235312 libllama-cli-impl.so
libllama-common.so -> libllama-common.so.1
libllama-common.so.1 -> libllama-common.so.1.1.1
c7e7749ec100f405dc2eecd04624d1dfb4c4d80f36cb3355ae627bf75b79323f 6434040 libllama-common.so.1.1.1
01d86cedced1fc85e9f94ca6f5b041dbe12cc4b9a0fa9b606de8eb66a702c04b 170568 libllama-completion-impl.so
332248d5f096197996f87a946e37f1f944864243dc9db24958f6b4641db96274 73880 libllama-fit-params-impl.so
ec6d0b6a2ba043d887dd1b5b17cdb5cb0484c79311c03133e23cb4d745ae9036 157360 libllama-perplexity-impl.so
8ea80c1b8dde4684a7ca7e6a5dd883835ab5baeadd0fdec391b623b583d63d29 151632 libllama-quantize-impl.so
2dec7986261ff291a22f1aac0f834a53019da128aa9864f65bddc308323773d8 7648896 libllama-server-impl.so
libllama.so -> libllama.so.1
libllama.so.1 -> libllama.so.1.1.1
d2e6bf89ce87524152b06b2e02aaf210e50bb4ec3fc87b44e49da3977b26be3f 5860056 libllama.so.1.1.1
libmtmd.so -> libmtmd.so.1
libmtmd.so.1 -> libmtmd.so.1.1.1
58461a1398c816b9247461c3f8ec13bb67b53a01383d4a5fa569533d34ec0d1f 3218208 libmtmd.so.1.1.1
857e6bebcc793501652f62b28296556ffa8c74ea7a8e494279a3555a1037eb35 149896 llama
487631f714c1d018b535541ddcf3f4b24747a88e14b75e6e4318655c098a26f3 70304 llama-batched-bench
8799a172408e3e4b4fd4199877b0e118e6d9a416f05a8ef4e451e4471c50b1e6 72448 llama-bench
4102f5eb62b99f8066b569cd1b8baf97ab24b35452ea98b4edeb14c07e522a29 1397504 llama-cli
aa5666db4c6d913a4394a1451c632aa77cfa19df773189bc6935872fba07d1aa 70304 llama-completion
500c1742da6a5afcd318ba73cc595d63f798ac4aaf35e881250dcb590beec9e9 8557024 llama-connect
d55707e783141a0ddad9132f5760d41398882a3f28ee3f27fb5d0357cba0cedf 70304 llama-fit-params
265799b973e965640c69c0b0a29b7a9f415beb72d246c943cfd4ec72dc809dc9 71432 llama-gemma3-cli
73a9798783cc4ca809b3e921a5b042615be2b43aa7eaa0e46730362bfc4bbe66 78016 llama-gguf-split
ab874dd3a947fabf9f62b4fa7eb3fa51e11045916b9a2404eda77563207a10a3 228552 llama-imatrix
265799b973e965640c69c0b0a29b7a9f415beb72d246c943cfd4ec72dc809dc9 71432 llama-llava-cli
265799b973e965640c69c0b0a29b7a9f415beb72d246c943cfd4ec72dc809dc9 71432 llama-minicpmv-cli
2bc00ba15b7ed526c694caa26d86fedfe493400a64742c7ca355e7ec32afa46d 148184 llama-mtmd-cli
6d89d326162d54be73c7c05ccaa85e4729f5efbe01fce2eea158f802db1538cc 76008 llama-mtmd-debug
16f5d2d9f265d2ac8645cff98f785c70e2832b24b64f163a1d62e80a7e6e98d7 70304 llama-perplexity
ac5cbc6d670e57d6bff6e2ab862db60f7bbfe95e6b514bf6bab4bb7b8cb5a24b 72448 llama-quantize
265799b973e965640c69c0b0a29b7a9f415beb72d246c943cfd4ec72dc809dc9 71432 llama-qwen2vl-cli
781ff380cef8f1897bc33e45029fb91ee83661c37d235533efeb9558165a60fa 75896 llama-results
7ac7108cca93a969bfe7a92cf7bfa4b6432690d991a7edd415e5556649580230 72448 llama-server
aee59b5445b13378379b58ba7c9233e1811519789158ce04382674cab4bd06a2 74800 llama-tokenize
03d534bb4a67ca96c1f4676e0ceb932a1fcc2df7683ac30edd89d5ec3f27a0f3 77144 llama-tts
""",
    f"llama-{LLAMA_CPP}-bin-win-cpu-x64.zip": """\
fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4 19741 LICENSE-LLVM-OpenMP
4332395cd208e8fbdee9fcf6fd03fc6a3809dd102a149d0cc180289ebc3e16d9 858112 ggml-base.dll
891674663c4ae3c95e447029bc7684a70a34c82053f7dfa34cb1bd44a74b597d 1521664 ggml-cpu-alderlake.dll
ff75d036fc2475c748433b9d3b7c404ab056e27b2d56bbe3d093e88528a532fa 1756672 ggml-cpu-cannonlake.dll
a10c1fb184cecec9f4d630d403ac0fde811474e705988eb1556c738fdaa8dfb4 1726464 ggml-cpu-cascadelake.dll
2c20d1719561a4e0511dbeb0f8043b352ff6e15650cce07ff96a507a4531b609 1735168 ggml-cpu-cooperlake.dll
01fee646716ea746a48ef224b1d238480092f4cc3660a0fa7e371c7b4a485a9e 1528320 ggml-cpu-haswell.dll
44439fb7f6989057e08fd68e38376871aecc1e017b9f813d240ef13355d4a507 1735168 ggml-cpu-icelake.dll
d6da95fc93981f9b11821e700f49c9f8224a6696d93650cec79e42b3415a35f5 1393664 ggml-cpu-ivybridge.dll
1fd16d1d2cc4658d84c843a52b2ca1060fafbf74ef45c5ca04ef706cd0baa0f2 1389056 ggml-cpu-piledriver.dll
1a24fa90214690b4cac0868516c873447cd59e4a970551ffc052921565c2ee07 1364992 ggml-cpu-sandybridge.dll
fe583635d5941a1c3f7be9c974da255ff04c89fb1c2033a61696e9cb66384f5e 2013696 ggml-cpu-sapphirerapids.dll
090af566febfaef6b1219d62d2a06903f256464f646c29142ce79508c854db8f 1747968 ggml-cpu-skylakex.dll
cc031a7b08f5738749e291fd4d0fdd44b13e97fc3815646876361c3f347bbeb5 988160 ggml-cpu-sse42.dll
f56afd04d928eeafa2bde0a83eaa84066d58c8e90af4f07de526ede2f8d35a7b 979968 ggml-cpu-x64.dll
a81c8de7bf3389017061c90edfc5d136a89b6c0c76ee844840b2a4063e89b522 1743872 ggml-cpu-zen4.dll
66802796a1717250248540e635651ae1fe6c45e6ea0bb685bd742af1a82d3306 121344 ggml-rpc-server.exe
10100efa40da181db8fb62b1bcbf0b1a3adf0269692fd83b5772eceeb49ba8fd 250368 ggml-rpc.dll
fd68dda583c8a57f2d88a756c8b1da096edbb0185322439999a34656f842830d 78848 ggml.dll
1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40 856064 libomp.dll
9b4f637c948e815fa2ecbe28d1767b953c9407eb6af6d490527f253ca117571a 62976 llama-batched-bench-impl.dll
a5f90f904308013250ccf08b16b1636b3011f6b2e7032be73ba58abb6656f4fd 10240 llama-batched-bench.exe
e8fb668256939d275a0b76725fb9d6dd2dacafd1d512e2e83022052e530908fb 408576 llama-bench-impl.dll
68451fa04ec27414eaef7fa5bdbcf8e08e7ae14a26d058b6b33c12047b9f25bc 9728 llama-bench.exe
08ebd96e705a27ee566bc8751f80dc255d377bf242bd0f9c5efaebc4a851abb6 3448320 llama-cli-impl.dll
52d0abbaa02326b157a5fc08c1a183701c919eddf7759afec3fe301de88a440b 9728 llama-cli.exe
f16665cc8d87f750cf7aee151bd6a6c9fe89d505eb7400d9912da8dd17436571 8875008 llama-common.dll
d8284bbcbeadc07eb4baa7a22408fecabdd691354e7b9aac5bc7ea2e36e456fe 142848 llama-completion-impl.dll
9866789d555b83ba1391189bdf1b10b37982327db7818d234d38356cded5ef94 10240 llama-completion.exe
b3d08d4e2fdc4e27722903bf7716c47b2caad6fa9790d211f172acaf0055a82b 11804160 llama-connect.exe
cab26b166bdce2e067f0ead9bdf80fec2e4a38f6405a0cfc9524f93e6b78db32 48640 llama-fit-params-impl.dll
92ec8e138ad68c13fafe3a9005c1372f012079cf5e2ce8944767fbff4e43d34d 10240 llama-fit-params.exe
6d58ee5f5e809d50a9a930567f336f4345bb4b70897b58b096a16606e446a940 27648 llama-gemma3-cli.exe
00db217d369e020426c660c77e64d3dd619dcf616a89754c620bddc67f891bf9 61952 llama-gguf-split.exe
073657cabfb64037fe7f66c46d839bd997c217ee0977eaf40e9f4758172e5363 257024 llama-imatrix.exe
6d58ee5f5e809d50a9a930567f336f4345bb4b70897b58b096a16606e446a940 27648 llama-llava-cli.exe
6d58ee5f5e809d50a9a930567f336f4345bb4b70897b58b096a16606e446a940 27648 llama-minicpmv-cli.exe
dfd9f05bbd2b84c1b8ab6e3be75a7dcb8d56b834b42914a109312fe07af231d7 99840 llama-mtmd-cli.exe
c808d693073ffb393d0cb6ebb5f55fbe9908f4eb97254c1cc235e01bb7c8a55b 57856 llama-mtmd-debug.exe
7aac22852c731550b495e638302b63ea0665c5e1834dc8e663d1d27dd1d7d195 199168 llama-perplexity-impl.dll
5bc556c22bf97dff5984e778aac366b3095c1e0bb20456fab73bd09b81a59733 10240 llama-perplexity.exe
acd14967cfb705ec8cdb68981f9e6065becbb03ee4b8ee63e5fd75b4b988e28d 166912 llama-quantize-impl.dll
abf2ea3bd02012017a090762ed89895d209f2144fc3629d1ed6a267ee2ee27e0 10240 llama-quantize.exe
6d58ee5f5e809d50a9a930567f336f4345bb4b70897b58b096a16606e446a940 27648 llama-qwen2vl-cli.exe
a5d2348ed87acdbc472deca168b1edaf26e275a05ad861912139d60914af7797 48128 llama-results.exe
54b8b743b331d11eed21ba4e65ada0a1e2be135dbaf7ef117c2e0ddf00e78acb 10349568 llama-server-impl.dll
3f66daa0c5ab3d8c3df4a7d01f0de8d044caaf90ed12434b1b59111f0bfff903 10240 llama-server.exe
6b7c98508c0037103650336b18e1515f9a94da8e98a5e402fc7fc25204c240ca 60416 llama-tokenize.exe
87f54a5175e94bc43de50c365c40aaafe9f173e9a9eb0bd87a9f15acd15a29d4 49664 llama-tts.exe
8e38df3b9a0e2b837355b3ed50a2503ac9b11adae3f1c1dc8c262e02b23262b0 4420608 llama.dll
b842a1b70be49b217b7a62c0d3371c231f6cbfb4ab72e8f9cf0651a78ff575fa 3477504 llama.exe
dee4a52e9b54b4c66739a5cb19b9a3487249fc93749744a9e5258c546655e33e 3364352 mtmd.dll
""",
    f"llama-{LLAMA_CPP}-bin-win-cpu-arm64.zip": """\
fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4 19741 LICENSE-LLVM-OpenMP
dd9b6caf5d78c0127ff64d6228877e9e4a27073c29d42145041f6cfaf12f0bb7 726528 ggml-base.dll
bf96e6e5df7e9ccf657e838574e4b72315ee132f6687ec528b4d8ff6579f7975 910848 ggml-cpu.dll
4939f8c30fe1c741c04b4131b254cc04972c6b80f36271340b0f4db9154aa376 110592 ggml-rpc-server.exe
25eb6bfdcc2b5f61400a1a15d53ab182262b0e1b278ede7316c93feed675dee1 232960 ggml-rpc.dll
e244a04f8857385396ec373fed61eca4d27e0c339da10382a2c2408093015629 70144 ggml.dll
190b39fe8c05d985b1dce3fd01f35ce1327954562c4e128b1d107e5033f83d61 786432 libomp.dll
c2fe7121b436eae8a9de83d347ce8fadc90f4831d554c8cfc8bf95061962b38e 48128 llama-batched-bench-impl.dll
54ff7b74fe15bf33d2cb603748c024678c8660b02ba598ba377622c12306854d 10752 llama-batched-bench.exe
80a6e86ad424a50a8877035650829ff87d72f9c433e14cb3e01eb4a440d93569 340480 llama-bench-impl.dll
095d56cf9e7397ebc7f17546b906f023e76ee1963a5b734838ec1891b4dcd0f3 10752 llama-bench.exe
52b21751e11bd119ae01bdce70b874da98a2380c9d33e0883a6adb4f99b0a8f8 3145728 llama-cli-impl.dll
03e56377c9866045709299182bf2ce7da23d9e132c023aa858db7c4590addfd3 10752 llama-cli.exe
1afc86353bf64d0dfc3dc873f56892ee236c5a873de679c8d24a88d9326d0718 7795200 llama-common.dll
d6bb66ff479dc21882a2ceba209d559afba82503495ae58586cec87c18318bb4 125952 llama-completion-impl.dll
28e97b922c807b675814370c7a2a8b437431f5cd335c060163df4d27d60d9850 10752 llama-completion.exe
2a9942614c9057797191a4743a48c32f0894f1af6334e48a54efaf8cf538be73 39424 llama-fit-params-impl.dll
81a33566f5194a47cbc7c880a8a878487a53aed4c4704cfc3af7404229aa375c 10752 llama-fit-params.exe
5ae9bf65939542218fa890d456ef60f5f626b5a2573798237899596ddb2b1961 25088 llama-gemma3-cli.exe
0af5f6fdce413450b3c42a2195b92830788f5081c1a428156f9309ee1dc49e6c 63488 llama-gguf-split.exe
fcd1dbb9fc9e6cc147efc90e55f5d95eef29f6078564184b23078c3be891be57 200704 llama-imatrix.exe
5ae9bf65939542218fa890d456ef60f5f626b5a2573798237899596ddb2b1961 25088 llama-llava-cli.exe
5ae9bf65939542218fa890d456ef60f5f626b5a2573798237899596ddb2b1961 25088 llama-minicpmv-cli.exe
31d52bdba50f8f8711c63bb561f8271ec4d1059efa7cd3f05e1469540ceebf31 80896 llama-mtmd-cli.exe
618b48fc479190d8fd4996aafc283df252e82b52ca09bb5367e87d29ec4d71e6 45056 llama-mtmd-debug.exe
33fd6b2e65adcc9d8f563502965977af24f2abb5a5270f0ecbd7508361245b4a 154112 llama-perplexity-impl.dll
58564e030f357bacfe8cb4c26960519101319bd2db7c5a56dac16e6ecff83bb5 10752 llama-perplexity.exe
6cd4443f6a9d5cb181dd432e83f9e29135d6f838f1466fd4ec6a74a8b8abed15 150016 llama-quantize-impl.dll
5bffba7ec39eb96a9e6292035f100c377d8ef71f7a4214d77c7944e1b991d40e 10752 llama-quantize.exe
5ae9bf65939542218fa890d456ef60f5f626b5a2573798237899596ddb2b1961 25088 llama-qwen2vl-cli.exe
bd8d8b38a37614c017eead0a8a1bbbb406f98f843b3b42126d2d7a2f7f2b3424 39424 llama-results.exe
389613c68248715aeed20dea3fb8060eac355d40663b4cb09ed0b79ec50539d5 9332736 llama-server-impl.dll
dbbaa77e7bd4a04aafb47b3f8e39396f11785f739602f4529d101429f2c29755 10752 llama-server.exe
5f1d0fa2d9496db2dc5d39d15c36bea4478f78536df95b435a5c75ab70011cb2 51712 llama-tokenize.exe
dbc9923b9c48e2d686f2fca0cb373cd5d27c236db06e99a0b0dc3f477fd9cff7 39936 llama-tts.exe
a21c6c6c6cbd1096d39955bf8c549e0b527c1610adbeba4a57ecfacdad12a3c1 3836928 llama.dll
bc49801ce830fc8b4c89befb799c61338ea3dae9b100301aad6422aef15988ff 3194368 llama.exe
f43ecad65f39f9ef310e35aa280c69ecb6a83c15c320a21bc1eb6f2c8eb22e80 2857472 mtmd.dll
""",
}
"""What each archive of :data:`_ASSETS` unpacks to (its top folder stripped), one entry per line:
a file as its SHA-256, its size in bytes and its path; a symbolic link as its path, ``->`` and
where it points. Read from the archive whose SHA-256 is the one its release publishes. Keep with
the pin."""
_CONVERTER = """\
7846a3a37db04d2602da5ef302a95e9cbedd5e57 21402 conversion/__init__.py
844925dca7be44a648c6011f4ef60e4f6ea0d612 3229 conversion/afmoe.py
54e2040373ebc0d5aa2b7358b785181e636e9956 2862 conversion/apertus.py
843e24a7b9edcb0a981af546cdca426d78688052 6867 conversion/arctic.py
769bdd56780ebf3828ef7c7e35acb0d04fdcd5ef 2550 conversion/baichuan.py
18fe8a2b700605c99dad67683e9e0f8130e0e2e1 10125 conversion/bailingmoe.py
36b931564927f4eff5354bbe61d9c8341718f00b 14059 conversion/bailingmoe3.py
6f1beec93772c036fcfcae829b08f20955f4795a 190850 conversion/base.py
66b28d8f677c49a8a4fe0dcc3a871523308dfcae 7025 conversion/beam.py
f9bfe89641f60e957e8f4de1314e669c3761d8b8 34443 conversion/bert.py
e29675727b18966c6b75553332e998a54d3c0d9c 1058 conversion/bienenelfe1.py
82bcadaf9a69839662e72efcc00d7a52a64c835d 1883 conversion/bitnet.py
9654cd4a0f51b50e561555c81e371aaa508a277c 2983 conversion/bloom.py
8f2065df6634367853236fda5b3e3b3b96160fb1 2436 conversion/chameleon.py
fb10393cbdcdd4a2886e7f42d3e0a856b831643e 7953 conversion/chatglm.py
d438228e5acbdd80026efb11a1037d8e1e1480e4 22874 conversion/chatterbox.py
ff9afa801c1b89f2b7af343a52310a964d02c63a 8317 conversion/clef.py
d757b64ede6bf5d2ab38a14df2f92edf19845d89 1471 conversion/clover.py
1c7f1129b549ed2511ae1640b3204454ad5c568d 1020 conversion/codeshell.py
13c314441bfaa2663ade2c279367aa64f4f8fe63 1085 conversion/cogvlm.py
332eb5526438ce3f263047e9148a3c8943001cf7 8358 conversion/cohere_asr.py
0db6eb68afc8bf3a3c52fe35ca0a82f120de6969 9482 conversion/command_r.py
d37ce83e784577082d93ba82398dd101bd0edca1 3689 conversion/dbrx.py
2ccaa92a98efe28131ff95a44f47358a604b8628 9382 conversion/deci.py
733a5e5f9a2cf9f9d16493bdccdec7c8f202f71e 51610 conversion/deepseek.py
9a03b9912460610056bab5e70da35c6f246a1845 25312 conversion/deepseek41.py
df07add83cbf31f176634b46f87f52773c6ca420 2731 conversion/domynedge.py
ffa3b6db4459cb1370fdbe692fa887190ec968f5 1202 conversion/dots1.py
e34793e58bafb526a53a459b89d31573d3d24e60 16920 conversion/dots3.py
ace6aa9a13d5de8e50d8c5b28ca7c2573300b62c 2142 conversion/dotsocr.py
9b490900a44dbe676aa37742701b4540666ebee3 21673 conversion/drama3.py
46c245eeea9921a9588c43d52ec2b4602f0cdc1f 2870 conversion/dream.py
4877b30f7b029e250d76b6e769046310700c47aa 7050 conversion/ergo.py
3c4226a2598af81188e5f6f6b549ecc9885ce7b1 8835 conversion/ernie.py
0919d2ffafe8a04df86ca62f46213cab02b79be0 15303 conversion/exaone.py
50537a7980d7d8355ebad27b6498e10582205523 2888 conversion/falcon.py
6686f7001c7a2dbe0779e73f00c2129e2c750667 5506 conversion/falcon_h1.py
563b52b126afaef7baee6f1bcfdacad207d4a8f7 6381 conversion/fish_s2.py
a69314a9bcc8be78968b0d73a184d4a869dc638a 1581 conversion/flint.py
141e76f86d3eba7fb0319e8ba0407fd4eb4d92e5 58320 conversion/gemma.py
4aa2288dea73b9355eaa33a1008d0cee9b859ba4 27309 conversion/glm.py
4ec8f0544a9a427df07de7395f53a12348bae8cb 3250 conversion/gpt2.py
22ce9d1715d1a8aef1c60c18a6c440dd45321ae0 6152 conversion/gpt_oss.py
0b0e91c4f516c97f41563f0810ac1e61dc98f71d 2949 conversion/gptneox.py
66b03ceca52c621e1ebfe8e62865dbc2aa2dcf0d 40961 conversion/granite.py
b966361d299d1ee017fb9314500241e55eef76c2 5204 conversion/grok.py
f418f18ac407854607134cee9f5e90d666805b5f 4864 conversion/grovemoe.py
764da4b970dc81f0e1b358ebd7cf3b650b4d262e 4586 conversion/h2o_lightning.py
9e4d8b2b89eef3530510b5a76f511023fe8e3f12 2808 conversion/higgs_audio.py
3684fe912a15aac73e617fb51e0903e74b3cc711 3802 conversion/hrm_text.py
2088953c1aa1a2b215a4dae3663797604f1d4538 22493 conversion/hunyuan.py
358e21fe59ae1448f48e7f1d89f936a7a7b1dd9c 11833 conversion/hy_v4.py
309b61b64e68934db87410a34b240ddb7509cd72 33068 conversion/hy_v4_flash.py
0184c99900215cb3ac7beb55b903200204001c14 35659 conversion/inkling2.py
b1c7bddd39d15b0ee30df40a829648f8238b894a 10988 conversion/internlm.py
799e23f5f58a5ea580e3d34b148b2b0dc9d7c28b 4523 conversion/internvl.py
f3f96c3efd6551e95ace72e1a6a7de3644aa40fe 4180 conversion/jais.py
a2e642cb0168f287fdfc5e82997d778aacbaf297 5055 conversion/jamba.py
0f71ab3cd66b94acdb0f06c63fe61ed14ef3c953 4390 conversion/januspro.py
8122005f5153de40e5a66620a3962e7056d006bd 4966 conversion/k2_horizon.py
6ea151f72d8f752842f9a00b1906fcb890c23948 18065 conversion/kimi_k3.py
c205003a5958523f5e9719a5efe202c644e02446 11647 conversion/kimi_linear.py
8234ac0271d44a2a6e356ce5a8fddb5356b2f6fd 8869 conversion/kimivl.py
945eccdaa27107baa50d78cce9f5802bd41ef1ca 19471 conversion/kokoro.py
29e0b3d6b318b73aa7f5c608103b9e3a90ddd271 10564 conversion/laguna.py
5c319ec25fb3e8b88fb642bc0ad58108211083f6 14148 conversion/lev.py
61b7a0b2b9f0ea8691a668549828feb353391ea3 24228 conversion/lfm2.py
6acb341efbd6a8b3bddd4b3a8a49f150154b8441 32501 conversion/lfm3.py
8686fe5c9186887e7472f69d9904b7358dd83bc3 933 conversion/lighton_ocr.py
7d413302b8c4b4a11e603c809ba06fa98965b08f 8673 conversion/limite.py
7f91536e13e047cb6a1646f15a6c6871ff67747a 7090 conversion/llada.py
8596cc3f47a1f9abb1c0c08a842f4f6c4867d91c 20337 conversion/llama.py
280e309dd5a14ee4fc19f870525a6b19b986e338 1713 conversion/llama4.py
e193f0b95da425ee69e66d6b224e7c41309fcb94 7168 conversion/llava.py
13e3b82021d10b10a415d88d895c5e395e901616 3414 conversion/magevl.py
2e291b8a96187b647b5547cde425e4209d70b561 453 conversion/maincoder.py
8a2a4637529a4f8140836ab089654684f85f96c9 9739 conversion/mamba.py
fb0e87804d53f5ff027921dadc94ab4973268ce0 3588 conversion/maple.py
9dc2192f377896a72cb5b599d32123d09065ecdf 5993 conversion/mellum.py
a073ed4df0a9c79b827e10b2a143600f5d2b9d16 11201 conversion/metis.py
982594e858cfa6a9ec44f1ad485eb54cf58bb2a1 23497 conversion/mimo.py
d230521dc060a1ba1a9b3010f05c5fec1eb3723f 16267 conversion/minicpm.py
c9f512f5fa6fc392667cbc95c9dd8542338a540e 14511 conversion/minimax.py
2fbba8fab4a82276ae4f904d454819aa8c74b746 13405 conversion/minimax_music3.py
b2b5b255786aad0f7a8637e2df03de0201cac6da 9387 conversion/mistral.py
7a2c733036b1b0268520da2f4078a262c3473e73 6523 conversion/mistral3.py
dea6b3ecb9b2071b6accf934894042f0327cb0b0 10491 conversion/mistral4.py
028319385a1cffb813f49257e8c85e565bca181b 19584 conversion/moshi.py
d5d849ff35a6fd05296e3b55ba3bc3bf5dc057ed 2098 conversion/mpt.py
f00b3e6b582350217aa1897b4810f13a6d1c3ac5 8090 conversion/muse_glimmer.py
5378b43aca211a091d55d8bf368e2a6527c3527f 9860 conversion/muse_spark.py
a5b269a7a2a76a5ccaf4c6eac7c9201a1f215578 837 conversion/nanbeige.py
76aa357ab952b5661931dd7a66814d44040fb600 50471 conversion/nemotron.py
e6faa1975864870b2be71ec2eae9e9c43e15b6fb 4521 conversion/olmo.py
8863378bbfaad776d235f56a3a3af3913b3d6a12 3724 conversion/openelm.py
3e4c633c18698590c73f97beab48839d3e1172ba 1718 conversion/orion.py
74c76532b5a6b1beb69e58b9b93daa5cf64eb91a 1841 conversion/pangu.py
7d2532067bb0f2053ddc4a31cf493fa9318ad6c8 18221 conversion/phi.py
345621b9a549e9f2af78c56724fea99bb8140f3c 6103 conversion/phonon.py
acd9ce1cf702e8c8d7c6e8e9556b7d737ca7ed52 1408 conversion/pixtral.py
a843e059a11ff2db0c89c1375bd2960e3c908d90 9538 conversion/plamo.py
bca0147e63008dead3f62de80b12a9efa3a83b63 835 conversion/plm.py
02de686f47a36ca0e674510bec268259f6f25eef 26963 conversion/pockettts.py
6507d29faecb79376f4e0eea5ab2899130e6ad3c 4825 conversion/pplx_decider.py
c48f43a367678cb990e460678498001c69e2418c 59168 conversion/qwen.py
1ea14692bc4cdba2bfc2545ff1a65db1372827be 30757 conversion/qwen3tts.py
ecffdae1a2db3f322adf67164287fced165aa0fc 18715 conversion/qwen3vl.py
409fe405c4c070f4c2f96c093e291ef4230f9aae 13766 conversion/qwen4exp.py
579a86a99f57f610d5ce7e5bc302020dba8222d7 9152 conversion/qwenvl.py
6a195766b84cfa9d6d47433d020433d0b8280c31 11910 conversion/raon1_mini.py
d6361512f716b537e652741a36981fe2bb02bc27 3274 conversion/refact.py
13cb77367ed4a2513096aaaf1fbd85278e65b487 4918 conversion/ricursive.py
e6fa84264efd433e81dd3b3697e5b0b9039a7989 14442 conversion/rwkv.py
fdb3e78da66a96c7926b3972805b15878e9c9e13 1074 conversion/sarashina2.py
bde5f9d9b38811792528c49b682a0808e3f19eae 5554 conversion/sensenova_u1.py
73d07b51a341324782039752463877341b9986a7 3517 conversion/smallthinker.py
0cccb8f6f97b3409f2f47f5c7b058c8242140925 2153 conversion/smolvlm.py
cf4c959c6ba00048b50acfe39c3ca3b7c081acb0 5059 conversion/soprano.py
d4ce1c53c0cba57414b8bbcc37bd7bb27a6af244 6319 conversion/spark2_5.py
0af91d90a3445519019cf8853ca829b212b25aff 4127 conversion/stablelm.py
4a726ac36ad9c2e9b74d5661580912dc86c30bc8 982 conversion/starcoder.py
93eb3134e09e578e66a59d720282014a8300dba6 16724 conversion/step3.py
e42525794098d2fb6b34d821b74073ff7e781ebe 14267 conversion/t5.py
31445243de8bf45c2c1a0537fc501de7eaddd32e 2138 conversion/talkie.py
6bfa5490732d01b564f3ad759973d5f665ab3ebf 21651 conversion/tiny_voca.py
4a246daa1466207ee1384040396467c3f1629a5f 11293 conversion/ultravox.py
f160c0e0198544e3f58e0716cfe07a6fcb8120a2 7177 conversion/vibevoice_asr.py
1e4595fa96a2812ace031ce12ba22eaf9fba4f59 2345 conversion/vllm_d3.py
3e7085f14e50da27b55327f95d48ffbe702bc6f4 5044 conversion/vllm_decision2.py
8fc855830c40f3f68abce31b06ee716b437ec02c 15528 conversion/voxcpm.py
c9a4b505da93900a72d6503fec09d732a2c57d9e 1772 conversion/wavtokenizer.py
5ee4670505ef755321695836573cc53584238aea 5765 conversion/xing.py
27fcff9d37a96310fcb6d9218e2c6549b6bdab64 3766 conversion/xverse.py
e9726107721533a90d8b236c98d61e7393094aff 2931 conversion/youtuvl.py
2242af8ebf60c5a40f609d3abe8bb7a3d038b179 11174 conversion/yue2.py
803fc908ae5b4cbe150570d88a0c701ec8d89393 6772 conversion/zaya1.py
bf1c7a62577a9d9327005562c8becb3291b03c85 31102 conversion/zonos3.py
11fa4a353cd8eedd92156f487ed409c06b5810e6 15178 convert_hf_to_gguf.py
76f67efdc6470081b512a8db5bf2b1d4962d9c3c 1072 gguf-py/LICENSE
ca7e09c68184f28b23a35ec7d611ff6ca117433c 3339 gguf-py/README.md
703b782b5fa6672020492918fa498a77f0e96dfa 1626 gguf-py/examples/reader.py
731873a7d666ca5a58dfb95a42bb809fe92fe747 1080 gguf-py/examples/writer.py
243defc4c1ca42d3713017d8902592f54ac849cd 219 gguf-py/gguf/__init__.py
a044d7fc7a296f22cc78587f896e1b90bbac1b78 320216 gguf-py/gguf/constants.py
651a81eb828248728f854c85c1a437b52892f275 478 gguf-py/gguf/gguf.py
e81268c12eafd1da3e99df6900d04526d928c53b 17100 gguf-py/gguf/gguf_reader.py
2803cba145c766acffdba54845b88a269750a619 86927 gguf-py/gguf/gguf_writer.py
eae6ab5c49ec94dcc66bab41f5c70fa9122583eb 11982 gguf-py/gguf/lazy.py
d5836cc68d7a96cd267e70800994bb3cc7bfcad0 39318 gguf-py/gguf/metadata.py
e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 0 gguf-py/gguf/py.typed
c7f97e51225290124efeb327ab959d489aba7b17 67627 gguf-py/gguf/quants.py
0b7545745bd172a224486b6324e23ae44266e315 7405 gguf-py/gguf/scripts/gguf_convert_endian.py
8177dff386c7ee1e130ed0a013c2d297ee866439 23104 gguf-py/gguf/scripts/gguf_dump.py
293316afed4e497ce3e426243d9fbd30193f5c30 64438 gguf-py/gguf/scripts/gguf_editor_gui.py
3ef98992197e987d8aefc8fb5f5bf9c787e9d06a 3725 gguf-py/gguf/scripts/gguf_hash.py
c67436bad4af6dfcf662b23aff3d3a5bb1d26257 10231 gguf-py/gguf/scripts/gguf_new_metadata.py
34c15073b03a7c9cda9c979371addff12344adc1 4584 gguf-py/gguf/scripts/gguf_set_metadata.py
86f53edfe09e086d1149eb41712eeb36998c2ce3 171540 gguf-py/gguf/tensor_mapping.py
154351d8ed63c50f8a66cc0bb9152ec020414077 13534 gguf-py/gguf/utility.py
9b8b87cf6be72c83cd945c8adf89eeeb0fd82a25 44624 gguf-py/gguf/vocab.py
538746817550cb6386cb71ec2e23f0b4f5e10ae3 1366 gguf-py/pyproject.toml
d23ff9cb7380c5e0f9e246398f2ad0bee49e6981 29 gguf-py/tests/__init__.py
e6564ed7d592911c19dd815afb64d90ede5d9afc 1568 gguf-py/tests/test_gguf_reader_validation.py
606b2c5f9bca86cae2cb1b53b59db9cc7f39c42c 908 gguf-py/tests/test_gguf_writer.py
b77c563ff25efddbd958744cf7fbc743a495a083 15628 gguf-py/tests/test_metadata.py
054e019c741f308efc453e978904de1cea8556eb 11363 gguf-py/tests/test_quants.py
"""
"""Every file of the converter's parts (``convert_hf_to_gguf.py``, the package it is split into, and
the gguf library) at the pinned commit, one per line: its git blob hash, its size in bytes and its
path, read from that commit's source archive. Each is downloaded from GitHub's raw files and
checked against its hash, so every file the converter runs is verified, the download's size is
known before it starts, and no listing is asked of GitHub's API. Keep with the pin."""
_TIMEOUT = 120


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def offline(*, asked: bool = False) -> bool:
    """Whether environment variables forbid downloading the tools: offline mode
    (``HF_HUB_OFFLINE``, ``ACTUATOR_OFFLINE``), and, for a download no one asked for (an export
    finding none), ``ACTUATOR_NO_AUTO_INSTALL_TOOLS``. ``asked``: the person asked for the
    install itself (the Training Engine add-on)."""
    return (
        _truthy("HF_HUB_OFFLINE")
        or _truthy("ACTUATOR_OFFLINE")
        or (not asked and _truthy("ACTUATOR_NO_AUTO_INSTALL_TOOLS"))
    )


def _asset() -> tuple[str, str] | None:
    system = platform.system()
    machine = platform.machine()
    found = _ASSETS.get((system, machine))
    if found is not None or system != "Windows":
        return found
    norm = machine.strip().lower()
    if norm in ("amd64", "x86_64", "x64"):
        return _ASSETS.get(("Windows", "amd64"))
    if norm in ("arm64", "aarch64"):
        return _ASSETS.get(("Windows", "arm64"))
    return None


def tools_published() -> bool:
    """Whether Actuator pins llama.cpp's prebuilt programs for this OS/architecture (:data:`_ASSETS`)."""
    return _asset() is not None


def unpublished() -> str:
    """Why this computer gets no llama.cpp tools from Actuator, as one clause. Actuator pins
    builds for Linux (x86_64/arm64), Apple Silicon Macs, and Windows (x64/arm64), and none is
    fetched without its pinned list."""
    return (
        "Actuator fetches llama.cpp's tools only on Linux (x86_64 or arm64), Apple Silicon Macs, "
        f"and Windows (x64 or arm64), not yet on {platform.system()} {platform.machine()}"
    )


def _converter_files() -> list[tuple[str, int, str]]:
    """``(hash, size, path)`` of each of :data:`_CONVERTER`'s files."""
    return [
        (sha, int(size), path)
        for sha, size, path in (line.split(" ", 2) for line in _CONVERTER.splitlines())
    ]


def _pinned(part: str) -> dict[str, tuple[str, int] | str] | None:
    """What the tools' folder ``part`` holds when it is the pinned copy: each path in it, to
    ``(hash, size)`` for a file or to where a symbolic link points (``bin``: :data:`_BINARIES`
    for this platform's archive; ``convert``: :data:`_CONVERTER`). ``None`` for ``bin`` where
    Actuator pins no build for this platform: whatever is there is the person's own,
    never a download of Actuator's."""
    if part == "convert":
        return {path: (sha, size) for sha, size, path in _converter_files()}
    found = _asset()
    listing = _BINARIES.get(found[0]) if found is not None else None
    if listing is None:
        return None
    pinned: dict[str, tuple[str, int] | str] = {}
    for line in listing.splitlines():
        if " -> " in line:
            path, target = line.split(" -> ", 1)
            pinned[path] = target
        else:
            sha, size, path = line.split(" ", 2)
            pinned[path] = (sha, int(size))
    return pinned


def _digest(part: str, data: bytes) -> str:
    """A file's hash as :func:`_pinned` records it: SHA-256 for the release's programs, the git
    blob hash for the converter's files."""
    if part == "bin":
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _entries(folder: Path, part: str) -> dict[str, Path]:
    """Everything under ``folder`` that is not a directory (a symbolic link to one included), by
    its path inside it; for the converter, without the ``__pycache__`` folders Python writes beside
    its files, which :func:`_without_bytecode` deletes before it runs."""
    found: dict[str, Path] = {}
    for top, dirs, files in os.walk(folder):
        here = Path(top)
        links = [name for name in dirs if (here / name).is_symlink()]
        dirs[:] = [
            name
            for name in dirs
            if name not in links and not (part == "convert" and name == "__pycache__")
        ]
        for name in (*files, *links):
            path = here / name
            found[path.relative_to(folder).as_posix()] = path
    return found


def _mismatch(root: Path, part: str) -> str | None:
    """Why the folder ``root/part`` is not the pinned copy (:func:`_pinned`), in a few words, or
    ``None`` when it is: each pinned file there with its size and hash, each link pointing where
    it should, and nothing else. ``None`` too where nothing is pinned (``bin`` on a platform
    Actuator pins no build for)."""
    pinned = _pinned(part)
    if pinned is None:
        return None
    folder = root / part
    if not folder.is_dir():
        return f"{part} is missing"
    try:
        entries = _entries(folder, part)
        extra = sorted(set(entries) - set(pinned))
        if extra:
            return f"{part}/{extra[0]} is not one of its files"
        files: list[tuple[str, Path, str]] = []
        for name, want in pinned.items():
            path = entries.get(name)
            if path is None:
                return f"{part}/{name} is missing"
            if isinstance(want, str):
                if not path.is_symlink() or os.readlink(path) != want:
                    return f"{part}/{name} is not the link it should be"
            elif path.is_symlink() or not path.is_file() or path.stat().st_size != want[1]:
                return f"{part}/{name} has changed"
            else:
                files.append((name, path, want[0]))
        for name, path, digest in files:  # the sizes first: they are cheap
            if _digest(part, path.read_bytes()) != digest:
                return f"{part}/{name} has changed"
    except FileNotFoundError:
        return f"{part} changed while checking"
    return None


def download_size() -> int | None:
    """The bytes installing the tools downloads (``0`` when they are here or Actuator pins
    no build for this platform): the release asset's size as its download answers, and the
    converter's files' (:data:`_CONVERTER`); ``None`` where the asset's cannot be read."""
    found = _asset()
    root = locate_tools(need_converter=True, need_quantize=True)
    if found is None or (_has_converter(root) and _has_quantize(root)):
        return 0
    request = urllib.request.Request(
        f"{_RELEASE}/{found[0]}", method="HEAD", headers={"User-Agent": "actuator"}
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as answer:
            size = answer.headers.get("Content-Length")
    except (OSError, ValueError, EOFError, http.client.HTTPException):
        return None
    if size is None or not str(size).isdigit():
        return None
    return int(size) + sum(entry[1] for entry in _converter_files())


def _cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "actuator" / "llama.cpp"


def _candidates() -> list[Path]:
    """Where the tools may be, in the order they are looked for: beside this environment's
    Python (``<sys.prefix>/llama.cpp``, where ``scripts/install.sh`` puts them), then the cache
    an export fetches them into when that is not writable (``~/.cache/actuator/llama.cpp``)."""
    primary, cached = Path(sys.prefix) / "llama.cpp", _cache_dir()
    return [primary, cached] if cached != primary else [primary]


def _exe() -> str:
    return ".exe" if os.name == "nt" or platform.system() == "Windows" else ""


def _has_converter(root: Path) -> bool:
    """Whether ``root`` holds a checked copy of the converter (:func:`_mismatch`)."""
    script = root / "convert" / "convert_hf_to_gguf.py"
    return script.is_file() and _mismatch(root, "convert") is None


def _has_program(root: Path, name: str) -> bool:
    """Whether ``root`` holds the release's program ``name`` in a checked copy of its programs
    (:func:`_mismatch`; the person's own where Actuator pins no build for this platform)."""
    return (root / "bin" / f"{name}{_exe()}").is_file() and _mismatch(root, "bin") is None


def _has_quantize(root: Path) -> bool:
    return _has_program(root, "llama-quantize")


def _has_imatrix(root: Path) -> bool:
    return _has_program(root, "llama-imatrix")


def _has_perplexity(root: Path) -> bool:
    return _has_program(root, "llama-perplexity")


def locate_tools(
    *,
    need_converter: bool = False,
    need_quantize: bool = False,
    need_imatrix: bool = False,
    need_perplexity: bool = False,
) -> Path:
    """Return the active llama.cpp tools directory: ``<sys.prefix>/llama.cpp`` first (matching
    ``scripts/install.sh``), falling back to ``~/.cache/actuator/llama.cpp`` if installed there
    (:func:`_candidates`). A part counts only as a checked copy (:func:`_has_converter`,
    :func:`_has_program`).

    When capability flags are passed, prefers a candidate directory satisfying ALL requested
    capabilities. When no flags are passed, prefers a complete directory having both the
    converter and ``llama-quantize`` over a partial directory having only one. With none, the
    first candidate, for a refusal to name where the tools were looked for.
    """
    candidates = _candidates()
    primary = candidates[0]

    if need_converter or need_quantize or need_imatrix or need_perplexity:
        for cand in candidates:
            if (
                (not need_converter or _has_converter(cand))
                and (not need_quantize or _has_quantize(cand))
                and (not need_imatrix or _has_imatrix(cand))
                and (not need_perplexity or _has_perplexity(cand))
            ):
                return cand
        for cand in candidates:
            if (
                (need_converter and _has_converter(cand))
                or (need_quantize and _has_quantize(cand))
                or (need_imatrix and _has_imatrix(cand))
                or (need_perplexity and _has_perplexity(cand))
            ):
                return cand
        return primary

    for cand in candidates:
        if _has_converter(cand) and _has_quantize(cand):
            return cand
    for cand in candidates:
        if _has_converter(cand) or _has_quantize(cand):
            return cand
    return primary


def _writable_target(preferred: Path | None = None) -> Path:
    candidates = [preferred] if preferred is not None else []
    candidates.extend(_candidates())
    for cand in candidates:
        if cand.exists():
            if os.access(cand, os.W_OK):
                return cand
            continue
        ancestor = next((p for p in cand.parents if p.exists()), None)
        if ancestor is not None and os.access(ancestor, os.W_OK):
            return cand
    return _cache_dir()


@contextlib.contextmanager
def _install_lock(target: Path) -> Iterator[None]:
    """Serialize llama.cpp tool installs and bytecode cleanup in ``target`` across processes."""
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target / ".llama-install.lock"
    with lock_path.open("a+b") as lock_fh:
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        else:
            try:
                import errno
                import msvcrt
            except ImportError:
                msvcrt = None
            if msvcrt is not None:
                lock_fh.seek(0, os.SEEK_END)
                if lock_fh.tell() == 0:
                    lock_fh.write(b"\0")
                    lock_fh.flush()
                lock_fh.seek(0)
                while True:
                    try:
                        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EDEADLK):
                            raise
                        time.sleep(0.05)
        try:
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            else:
                try:
                    import msvcrt

                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                except (ImportError, OSError):
                    pass


def _swap_dir(staged: Path, final: Path) -> None:
    """Replace ``final`` with ``staged`` via rename-aside so a crash or error never clobbers
    an existing working install."""
    backup = final.parent / f".{final.name}.old.{os.getpid()}.{time.time_ns()}"
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    moved_old = False
    if final.exists():
        final.rename(backup)
        moved_old = True
    try:
        staged.rename(final)
    except BaseException:
        if moved_old and backup.exists() and not final.exists():
            try:
                backup.rename(final)
            except OSError:
                pass
        raise
    if moved_old and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "actuator"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except (EOFError, http.client.IncompleteRead, http.client.HTTPException) as exc:
        raise OSError(f"download of {url} was interrupted: {exc}") from exc


def _validate_member(member: tarfile.TarInfo, dest_resolved: Path) -> None:
    """Manual path/symlink/hardlink/device validation for Python 3.11.0–3.11.3 where
    ``TarFile.extractall`` lacks ``filter="data"``."""
    if member.isdev():
        raise OSError(f"Refusing to extract special device member from archive: {member.name!r}")
    name_path = Path(member.name)
    if name_path.is_absolute() or ".." in name_path.parts:
        raise OSError(f"Refusing to extract unsafe archive path: {member.name!r}")
    target = (dest_resolved / name_path).resolve()
    if not target.is_relative_to(dest_resolved):
        raise OSError(f"Refusing to extract archive path escaping destination: {member.name!r}")
    if member.issym():
        link_path = Path(member.linkname)
        if link_path.is_absolute():
            raise OSError(
                f"Refusing to extract absolute symlink from archive: {member.name!r} -> {member.linkname!r}"
            )
        link_target = (target.parent / link_path).resolve()
        if not link_target.is_relative_to(dest_resolved):
            raise OSError(
                f"Refusing to extract escaping symlink from archive: {member.name!r} -> {member.linkname!r}"
            )
    elif member.islnk():
        link_path = Path(member.linkname)
        if link_path.is_absolute() or ".." in link_path.parts:
            raise OSError(
                f"Refusing to extract unsafe hardlink from archive: {member.name!r} -> {member.linkname!r}"
            )
        link_target = (dest_resolved / link_path).resolve()
        if not link_target.is_relative_to(dest_resolved):
            raise OSError(
                f"Refusing to extract escaping hardlink from archive: {member.name!r} -> {member.linkname!r}"
            )


def _extract_zip(archive: Path, dest: Path) -> None:
    """Extract a pinned ``.zip`` archive into ``dest`` with strict zip-slip checks.

    Strips a single shared top-level folder when every entry sits inside one; flat archives
    (such as llama.cpp's Windows CPU builds) unpack directly into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    try:
        with zipfile.ZipFile(archive, "r") as bundle:
            entries: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
            for info in bundle.infolist():
                raw = info.filename.replace("\\", "/")
                if not raw:
                    continue
                if raw.startswith("/") or PureWindowsPath(raw).drive:
                    raise OSError(f"Refusing to extract unsafe archive path: {info.filename!r}")
                posix_parts = PurePosixPath(raw).parts
                if ".." in posix_parts:
                    raise OSError(f"Refusing to extract unsafe archive path: {info.filename!r}")
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise OSError(f"Refusing to extract symlink from zip archive: {info.filename!r}")
                if info.is_dir():
                    continue
                parts = tuple(p for p in posix_parts if p not in ("", "."))
                if not parts:
                    continue
                entries.append((info, parts))
            strip_top = (
                bool(entries)
                and all(len(parts) > 1 for _, parts in entries)
                and len({parts[0] for _, parts in entries}) == 1
            )
            for info, parts in entries:
                out_parts = parts[1:] if strip_top else parts
                if not out_parts:
                    continue
                target = (dest_resolved / PurePosixPath(*out_parts)).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise OSError(
                        f"Refusing to extract archive path escaping destination: {info.filename!r}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except (EOFError, zipfile.BadZipFile, zlib.error) as exc:
        raise OSError(f"could not extract {archive.name}: {exc}") from exc


def _extract_stripped(archive: Path, dest: Path) -> None:
    if archive.suffix.lower() == ".zip":
        _extract_zip(archive, dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive, "r:gz") as bundle:
            members: list[tarfile.TarInfo] = []
            for member in bundle.getmembers():
                raw_path = Path(member.name)
                if raw_path.is_absolute() or ".." in raw_path.parts:
                    raise OSError(f"Refusing to extract unsafe archive path: {member.name!r}")
                parts = raw_path.parts[1:]
                if not parts:
                    continue
                member.name = "/".join(parts)
                if member.islnk():
                    raw_link = Path(member.linkname)
                    if raw_link.is_absolute() or ".." in raw_link.parts:
                        raise OSError(f"Refusing to extract unsafe hardlink: {member.linkname!r}")
                    link_parts = raw_link.parts[1:]
                    if not link_parts:
                        continue
                    member.linkname = "/".join(link_parts)
                members.append(member)
            if "filter" in inspect.signature(bundle.extractall).parameters:
                bundle.extractall(dest, members=members, filter="data")
            else:
                dest_resolved = dest.resolve()
                for member in members:
                    _validate_member(member, dest_resolved)
                    member.mode &= 0o777
                bundle.extractall(dest, members=members)
    except (EOFError, tarfile.TarError, zlib.error) as exc:
        raise OSError(f"could not extract {archive.name}: {exc}") from exc


def _ready(root: Path, *, converter: bool, quantize: bool, imatrix: bool) -> bool:
    """Whether ``root`` holds a checked copy of each part asked for."""
    return (
        (not converter or _has_converter(root))
        and (not quantize or _has_quantize(root))
        and (not imatrix or _has_imatrix(root))
    )


def _without_bytecode(root: Path) -> Path:
    """``root``, with its converter's ``__pycache__`` folders deleted: Python runs a compiled file
    found there in place of the checked source it was compiled from, so the converter compiles
    its checked files afresh each time it runs.

    Moves each ``__pycache__`` folder outside ``convert/`` (into ``root`` under a unique temporary
    name) before deleting it so concurrent processes never race on ``shutil.rmtree`` or see stray
    files inside ``convert/``, and skips any folder already removed by a sibling process."""
    convert = root / "convert"
    if not convert.is_dir() or not os.access(root, os.W_OK) or not os.access(convert, os.W_OK):
        return root
    pid = os.getpid()
    for idx, cache in enumerate(sorted(convert.rglob("__pycache__"), reverse=True)):
        trashed = root / f".pycache-rm-{pid}-{time.time_ns()}-{idx}"
        try:
            cache.rename(trashed)
        except (FileNotFoundError, PermissionError):
            continue
        except OSError:
            try:
                shutil.rmtree(cache)
            except (FileNotFoundError, PermissionError):
                continue
            continue
        shutil.rmtree(trashed, ignore_errors=True)
    return root


def _select_lock_target() -> Path:
    """Pick the writable directory that ``ensure_tools`` locks: prefer a writable candidate that
    already holds a ``bin`` or ``convert`` folder (so existing cache installs serialize on their
    own lock), else the first writable candidate."""
    for cand in _candidates():
        if ((cand / "bin").exists() or (cand / "convert").exists()) and os.access(cand, os.W_OK):
            return cand
    return _writable_target()


def ensure_tools(
    *,
    need_quantize: bool,
    need_imatrix: bool = False,
    need_converter: bool = True,
    say: Callable[[str], None] | None = None,
    asked: bool = False,
) -> Path | None:
    """Make sure the pinned llama.cpp converter (and its programs when requested) are here, each
    part checked against :func:`_pinned` now, right before they are used.

    Returns the directory holding a checked copy of every part asked for. A part that is missing,
    or present and failing the check (left by an older Actuator or another installer, or changed
    since), is downloaded afresh at the pinned release, checked before it is put in place, and a
    failing copy is replaced, said in one sentence first (on standard error, so it shows however
    ``say`` reports progress). Returns ``None`` when nothing can be downloaded and no copy failed:
    offline (:func:`offline`, ``asked`` as there), or for the programs a platform Actuator
    pins no build for; the caller then finds the tools missing. Raises ``OSError`` when a
    download or its check fails, or when a copy fails the check and cannot be replaced now, so
    that nothing of it is run."""
    asks = {"converter": need_converter, "quantize": need_quantize, "imatrix": need_imatrix}
    parts = [
        part
        for part, needed in (("bin", need_quantize or need_imatrix), ("convert", need_converter))
        if needed
    ]
    asset_info = _asset()
    if offline(asked=asked):
        cannot: str | None = (
            "offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE)"
            if offline(asked=True)
            else "ACTUATOR_NO_AUTO_INSTALL_TOOLS turns their download off"
        )
    elif (need_quantize or need_imatrix) and asset_info is None:
        cannot = unpublished()
    else:
        cannot = None

    # A ready copy in a read-only candidate cannot be concurrently replaced by Actuator.
    for cand in _candidates():
        if cand.exists() and not os.access(cand, os.W_OK) and _ready(cand, **asks):
            return cand

    target = _select_lock_target()
    # When nothing can be downloaded and the writable target does not exist yet, avoid creating
    # directories just for a lock file: verify any existing read-only copy and refuse or return.
    if cannot is not None and not target.exists():
        failed = [
            (root, why)
            for root in _candidates()
            for part in parts
            if (root / part).exists() and (why := _mismatch(root, part)) is not None
        ]
        if failed:
            root, why = failed[0]
            said = f"llama.cpp's export tools in {root} do not match the copy Actuator pins ({why})"
            raise OSError(f"{said}, and {cannot}, so they were not run")
        return None

    try:
        target.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        fallback = _cache_dir()
        if target == fallback:
            raise
        target = fallback
        target.mkdir(parents=True, exist_ok=True)

    emit = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
    with _install_lock(target):
        current = locate_tools(
            need_converter=need_converter,
            need_quantize=need_quantize,
            need_imatrix=need_imatrix,
        )
        if _ready(current, **asks):
            return _without_bytecode(current) if need_converter else current

        failed = [
            (root, why)
            for root in _candidates()
            for part in parts
            if (root / part).exists() and (why := _mismatch(root, part)) is not None
        ]
        if failed:
            root, why = failed[0]
            said = f"llama.cpp's export tools in {root} do not match the copy Actuator pins ({why})"
            if cannot is not None:
                raise OSError(f"{said}, and {cannot}, so they were not run")
            print(
                f"{said}, so they are replaced with a fresh download, checked file by file.",
                file=sys.stderr,
                flush=True,
            )
        elif cannot is not None:
            return None

        with tempfile.TemporaryDirectory(prefix=".llama-install-", dir=target) as scratch_str:
            scratch = Path(scratch_str)
            if (
                (need_quantize or need_imatrix)
                and asset_info is not None
                and not _ready(
                    target, converter=False, quantize=need_quantize, imatrix=need_imatrix
                )
            ):
                asset_name, expected_sha256 = asset_info
                bin_tar = scratch / asset_name
                emit(
                    f"  installing llama.cpp {LLAMA_CPP} binaries into {target} "
                    f"(SHA-256 verified) ..."
                )
                _download(f"{_RELEASE}/{asset_name}", bin_tar)
                actual = hashlib.sha256(bin_tar.read_bytes()).hexdigest()
                if actual != expected_sha256:
                    raise OSError(
                        f"{asset_name} SHA-256 mismatch (expected {expected_sha256}, got {actual})"
                    )
                _extract_stripped(bin_tar, scratch / "bin")
                unpacked = _mismatch(scratch, "bin")
                if unpacked is not None:
                    raise OSError(
                        f"{asset_name} unpacked to other files than the ones Actuator pins "
                        f"({unpacked})"
                    )
                _swap_dir(scratch / "bin", target / "bin")

            if need_converter and not _has_converter(target):
                emit(f"  installing llama.cpp {LLAMA_CPP} GGUF converter into {target} ...")
                staged_conv = scratch / "convert"
                for sha, _, path in _converter_files():
                    part = staged_conv / path
                    part.parent.mkdir(parents=True, exist_ok=True)
                    _download(f"{_RAW}/{path}", part)
                    if _digest("convert", part.read_bytes()) != sha:
                        raise OSError(
                            f"llama.cpp's {path} does not match its git hash at the pinned "
                            f"commit: the download is damaged or was altered"
                        )
                _swap_dir(staged_conv, target / "convert")

        return _without_bytecode(target) if need_converter else target


def _install() -> int:
    """``scripts/install.sh``'s step for llama.cpp's tools (``python -m
    actuator.actuators._gguf_tools``): the converter and the programs beside this Python, by
    :func:`ensure_tools` (a copy already here is checked, and one that fails replaced), each step
    printed; exit status 1, after the reason, when they could not be installed (the installer
    then ends on its own sentence)."""
    if not tools_published():
        print(f"  gguf       none: {unpublished()}; actuator export --gguf will need --converter")
        return 0
    try:
        tools = ensure_tools(need_quantize=True, need_converter=True, say=print, asked=True)
    except OSError as exc:
        print(f"  gguf       {exc}", file=sys.stderr)
        return 1
    if tools is None:
        print(
            "  gguf       offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE), so they were "
            "not downloaded",
            file=sys.stderr,
        )
        return 1
    print(f"  gguf       llama.cpp {LLAMA_CPP} in {tools}, every file checked")
    return 0


if __name__ == "__main__":
    sys.exit(_install())

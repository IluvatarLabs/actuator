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
import urllib.request
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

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

LLAMA_CPP = "b11669"
LLAMA_CPP_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
"""llama.cpp's stable release v0.7.0 is its build b11669, commit 620d222. Its converter runs under
Actuator's own Python, as Unsloth's and Axolotl's exports run it: llama.cpp's requirements pin
transformers 4.57.6, which cannot read the tokenizer files the training stack's transformers 5
writes, and ``[trl]`` installs everything the converter imports."""

_ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("Darwin", "arm64"): (
        f"llama-{LLAMA_CPP}-bin-macos-arm64.tar.gz",
        "dbed55493d72bc1ba2babc8770d669c2289b5bc4ee9fb2a4dfc158d45b7d13fd",
    ),
    ("Linux", "x86_64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz",
        "cf07c1c112d709bd67e522017471de57ed0ec8bea031d732c5422351c07f65ac",
    ),
    ("Linux", "aarch64"): (
        f"llama-{LLAMA_CPP}-bin-ubuntu-arm64.tar.gz",
        "9ac6fda2058d35677608a06f751a50122ddfa4ce0ddb7f084466b8e79b6d4a99",
    ),
}
"""The release's CPU build for each platform it publishes one for (``llama-quantize`` runs on the
CPU, so it is the one for every backend), and the archive's SHA-256 as GitHub publishes it for
the release asset (the release page; the API's ``digest``)."""
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP}"
_RAW = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_CPP_COMMIT}"
_BINARIES: dict[str, str] = {
    f"llama-{LLAMA_CPP}-bin-macos-arm64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
72162323fcee7d7889190899ca69ddbc1423c29e5f1f502e9bfd6dad003d8317 87696 ggml-metal-tuning
e5e80be949739e616bd11ec7bee841e80d22c11af0e5945bf987cff6e8e6daff 133136 ggml-rpc-server
35851d2f742b8bdda2ea9707ae4f9b8a8970d38b387ccdeb09fce518c64fda54 751240 libggml-base.0.27.0.dylib
libggml-base.0.dylib -> libggml-base.0.27.0.dylib
libggml-base.dylib -> libggml-base.0.dylib
12aefdc8dd4873d69554dc85a0dd09fffef9828e1fc9ecf6b48913ef2106b33a 58776 libggml-blas.0.27.0.dylib
libggml-blas.0.dylib -> libggml-blas.0.27.0.dylib
libggml-blas.dylib -> libggml-blas.0.dylib
f29b0322166bc9ea2a1f2482f9cd034959013228831f5bfd06aa770b75dd4d12 957408 libggml-cpu.0.27.0.dylib
libggml-cpu.0.dylib -> libggml-cpu.0.27.0.dylib
libggml-cpu.dylib -> libggml-cpu.0.dylib
448d7eafb7906c4bbd445cac28fad15ae9311b4315461283742a2fb1af2a5653 5587704 libggml-metal.0.27.0.dylib
libggml-metal.0.dylib -> libggml-metal.0.27.0.dylib
libggml-metal.dylib -> libggml-metal.0.dylib
547ac08b705a96e82ddb9fcfc2529472f97f5da1957984b3a7652cd5875d452d 242800 libggml-rpc.0.27.0.dylib
libggml-rpc.0.dylib -> libggml-rpc.0.27.0.dylib
libggml-rpc.dylib -> libggml-rpc.0.dylib
a97bc40525aea78834fdf28197b5b21f149b6d5ac2d3b615b95b86f775a69477 60016 libggml.0.27.0.dylib
libggml.0.dylib -> libggml.0.27.0.dylib
libggml.dylib -> libggml.0.dylib
55883543101b508dd945509c55860f7badd4286d669283e13afdfc2f54dbf623 56576 libllama-batched-bench-impl.dylib
698a7614525fae1a2d854bf4dba05f23d127b9916d156694775467904fac647d 323016 libllama-bench-impl.dylib
e9abe35a81bd5346fcd53160c25836447b8d7b566cf8673aee661b4e7a278bf6 237864 libllama-cli-impl.dylib
725c24d32d0abd5fd6d2baf589d5294bfea90c072ed4db99cb62fe88d4ed7f42 7785704 libllama-common.0.7.0.dylib
libllama-common.0.dylib -> libllama-common.0.7.0.dylib
libllama-common.dylib -> libllama-common.0.dylib
49f60dda87db4094b98141a5c7adc4321400ee957a12736765176cdca275eabb 121744 libllama-completion-impl.dylib
14b8f4a2858391b0f576a8fc5439fb6b9aa69eb36c82e9bfcdb28fd0df23a3ac 55264 libllama-fit-params-impl.dylib
743af2c79af7d04bfc4676ff0587a339a3792e2452041db84f44d050e8e6de92 156384 libllama-perplexity-impl.dylib
582dadbf515289d7a5dd5aa27be5fdcbe58cad0a2eb4eaa72a15087ad9d26864 96496 libllama-quantize-impl.dylib
f1fb36acea8df4eefd90aafe30af16a1a87d7f8b45da3576a3d64100cf18a435 9250520 libllama-server-impl.dylib
7d461aace0a3ace6d5733bde2ec2d03b54f00ef620a6f3bbedb735eb1cbb5035 3506144 libllama.0.7.0.dylib
libllama.0.dylib -> libllama.0.7.0.dylib
libllama.dylib -> libllama.0.dylib
b59316a5d3ad780edfe98df05bf4a3f24fd17eb9cc4d5c53324d5ef6882465b2 1419856 libmtmd.0.7.0.dylib
libmtmd.0.dylib -> libmtmd.0.7.0.dylib
libmtmd.dylib -> libmtmd.0.dylib
3c4fad1e432b6942e279bc102c9c4639e010e983e29e2580947929ae1f249c7b 107320 llama
64f9f09bd2bf1f9f2e9748e36a4dc802704ce8c3fa20eddfc314c6bebd3006a0 33488 llama-batched-bench
8e381bc0e4463985ccf1425e3628566664992230d545d4db0482f58482a4fb45 33464 llama-bench
67b08224c590a337389e8b46a8d6e49902b959be9922e572ffd81645bac1b084 49960 llama-cli
2b14c5f6bf13aec0118c0917797178d1300d85f8b8321a301fc8fc206c38a934 33472 llama-completion
5b46a82cfc32167e4851760cf51e4f891d42d1f891b4ad5ffcc17b09ce321848 102296 llama-cvector-generator
10c070346e874490fe66905acb69c6cd84e5745df503d336186072888fe0e919 99856 llama-export-lora
ceb4c943e71f731a60cbdb351928999822cd973b261b160c89e245b16fe8ba61 33472 llama-fit-params
f7f9126b0881654bdb4c9ceab6de40f42e31998fa0c775505b5979ef7e8e567e 35344 llama-gemma3-cli
b0e0b7e10eaa5e51d3ec05dcf1192e594248e9e14684a8deac3a7ae71bb2e87b 59952 llama-gguf-split
ce2afc6c4d5aa9a4fe5da7c6f720ea12af8e335127fde56bf67c8a5384ed3f1e 206320 llama-imatrix
9a77293c34faa94ae6955f9b1da3dca9fa55cf09fcd0fff87c96f5ec44b9d547 35344 llama-llava-cli
4baffe08bb410686ee032b1b2ff9a948bbde3fdc014dddf750f36978e3b40589 35344 llama-minicpmv-cli
38d1c70571928de6b7fb54efbed31847ed01d1f0d9cadf25c43fd273b5b360f9 85616 llama-mtmd-cli
9415b27059be9cbe5bd3bab202d5141941b32086cfd8c25c1536bddf8264aada 75824 llama-mtmd-debug
2efff38c7c52e14a9d9ba0d34319a572b514c79d1fb5f7804fbf87ae061980c4 33472 llama-perplexity
88a670a6136af2b1877305ece7e92fe470078a2425986b68ea25f886ddc9685b 33472 llama-quantize
9be4a36b2587c0216009b1ed59ac79b1e4dd2e885f326e8aeffac8aa37761d31 35344 llama-qwen2vl-cli
6d49341ed672c8ffd9db1e7c404f66839d9cbf94decb89034dd50f19e33019fa 58912 llama-results
981b460a278e9a0c880cef32d6fab42785a119084456b16845304cf38c32cf69 49984 llama-server
0f3c161faed20f9cfd4759b26283b266367327181ff4182a4c0803866812c7ad 58736 llama-tokenize
79dd3217746cda6998689ccb0b8ce2d33fa6944422d9522db256b6f0d58e42e2 57384 llama-tts
""",
    f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
14c986a62dd4d37672bc5789b01717db590a0dbe6c58219a67c722624621128d 195504 ggml-rpc-server
libggml-base.so -> libggml-base.so.0
libggml-base.so.0 -> libggml-base.so.0.27.0
2c6ac9a8ae7c1455382c50587fe7d275e0607dfdaec4dcdb18689f31f6174c65 897792 libggml-base.so.0.27.0
703dc62b89d2a6d700b8d276b3b4ae994caa3a315588b6038b4511549c4a308b 1416296 libggml-cpu-alderlake.so
b194dc5db78e21796342e573643006bcbd5ac3618b9ccbd08537bae0755c6972 1565672 libggml-cpu-cannonlake.so
47b94135ee53c347bf90461ea7f9c3a055fa19b9462ff220c90f4cfdfdf79a5c 1577664 libggml-cpu-cascadelake.so
b8dd831324fcc7e872ed66f840ead7f3cf7c571904db9b61574fb19ce00a935e 1573640 libggml-cpu-cooperlake.so
aec8dcc1487baeac0914aa3f6ba747beb868b61cd398e10c40c39addd2f80b64 1416296 libggml-cpu-haswell.so
eb79f0f5193557c52480cac8c85deb0f0e6793dd1cbd05793752071e5be10205 1577664 libggml-cpu-icelake.so
d2f79bcea05ed9fcf1b9e25bfaa9725655265cb7d7e0df79ffc9e996d1298820 1351944 libggml-cpu-ivybridge.so
c8fec8f0f12d6a1a222c35d265618c582eacc3fd933a76dbd65c587114ed65f0 1347848 libggml-cpu-piledriver.so
03a91516104c443a739804eef17c2d02bc6fe428b5399813c7e97e2282d29007 1350944 libggml-cpu-sandybridge.so
8a5d42ed076b212839c656d1e20731fb17b57b9f7ada0197680c735d70f15de2 1839968 libggml-cpu-sapphirerapids.so
b34c8498cfb5368fd968699df833f956adb35432118074b45c962454ca229515 1565672 libggml-cpu-skylakex.so
81d37cdf3002c8f8f9d44e90fff3d058c4952782aaec1d97bcb375c4db10c659 954536 libggml-cpu-sse42.so
2d1e8194f441ed4263bb28834cf44801a5e5e0a2592732fab5a2adc76b83290f 950536 libggml-cpu-x64.so
ccb8fff995e04e532dc535eba4d9a84cccd5acd7612326db14710d302f4a8e2f 1573640 libggml-cpu-zen4.so
e28139e2d982fb057b88d243e5b2e9d72c52f8b98ae910b1cf751240ef1f9803 319776 libggml-rpc.so
libggml.so -> libggml.so.0
libggml.so.0 -> libggml.so.0.27.0
8643a58bb37af6fb153e2ea98b48efa227855725ee51c05f4ca76b9867956463 51040 libggml.so.0.27.0
9b4858393df3784ea6ae5ac8175666220d267fc4122c58bb542fa56e39732918 48904 libllama-batched-bench-impl.so
aff2161cd84581fcc01f63c0d50755cf214f85e2b7a370df93b32f4d394bce38 490560 libllama-bench-impl.so
2cdd7c33a556ea1b7f395e9d07ae4e36738fe7bbcb1d9fbe2561d6c611b5d04d 259600 libllama-cli-impl.so
libllama-common.so -> libllama-common.so.0
libllama-common.so.0 -> libllama-common.so.0.7.0
462f7e9ce1c4c537533f1d4530b37201452599d90128c3c602507b315934e795 6499104 libllama-common.so.0.7.0
ecfa98316c65d1870a6a9108cbf7233bb41d8cf9a2f83b6a0ae0439b79388851 144864 libllama-completion-impl.so
5531413154cedff558afc2705c61d00a63382b2c1af2d563c0c3534625626ab3 39760 libllama-fit-params-impl.so
a6e6bedf9708c9c0299b73f818fbf6896a59cdf2225103b814504f45fdf2a18d 171912 libllama-perplexity-impl.so
8dd43c1fb15f2e6096237a5cc3aa52694b04978c176f10db28c27d15d6c1adcc 81840 libllama-quantize-impl.so
9119be58c6ffa251c824cdf51677215735d6f4bdab131b17e7e549ff4e1ddcf1 7533552 libllama-server-impl.so
libllama.so -> libllama.so.0
libllama.so.0 -> libllama.so.0.7.0
522213ae6b6019ba8d2673e9254990c52f0a1a5fb047c75bfb93be1b34fad839 5095048 libllama.so.0.7.0
libmtmd.so -> libmtmd.so.0
libmtmd.so.0 -> libmtmd.so.0.7.0
5dc23ec9996bacb9d2791e06848cce30e33901d131a0c61f9cf2b821a587b17e 1938632 libmtmd.so.0.7.0
ac97f1e759e69a2a29eb190311d72ad8ef617d67bd2809b1e69ef75698d047c4 62376 llama
3b70e62c5c5cf43c8c436622a845ad4b80c01837d6ba3a10c90e39b219bbd2ab 15976 llama-batched-bench
eb5a346dc5117b50de235458fb3f36523f6701e9a304cf6be4503ce39b9a69de 17864 llama-bench
3b7167843ffb0f3677be964dc80cfc59a0167c82e11eff62f6334f66e831f209 1478376 llama-cli
7119bef261611b26f326f7c4da4dc3fdeb7bb28e2faf1ec392bda7b21215ef52 15968 llama-completion
b2ad073a0c093706e5dfdfe2c9864d199ed921e49ea0383a7d0013e2ad8a81c8 15968 llama-fit-params
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-gemma3-cli
d371cd59cb824765a02ba4e9eb2d4590f80d866e47558a3426778d66836f1d33 48224 llama-gguf-split
f94936055229e72fc49c09508db219b9823506177ad8b92e7d7ac095b9a15dda 221232 llama-imatrix
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-llava-cli
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-minicpmv-cli
26582fa62309cc1c95a604d6b4e971dd46cea2073d681d454ce5cb2a57910228 96488 llama-mtmd-cli
a44b89623ddfab933b51e331a2832167c17ddf207466bb1f8d301606f5e47685 54376 llama-mtmd-debug
1c06240ed8594fd377d655aef2dab0865431e3e779c06638474c96b38e6d74a0 15968 llama-perplexity
f96817a1b89d49d011bfe10bd35248f38d1cbb0a6398bf86c890e59c3a6e68cd 17864 llama-quantize
053ff1b820407b8a1836b0b05d1ffcc91e56b6531f08d9b00b8dfb97a41de294 16952 llama-qwen2vl-cli
c26f6968ab1c1ad04ef1a7e2feb6139c8802bbb8f1df422c98250aa66170fd0b 50264 llama-results
3f2b53013c2eb596c8aca87e4740240a41f95bcebf72e61084d6d5ba0db761cc 17864 llama-server
10dfb17e6c44071e50df872fd898d77c6c2445cb049324b4ecdbecab52c9495a 45168 llama-tokenize
a414cb6ced4f89e11b71f7b1c4ccc2f616b43ad0ad58b70e2c08b8b4f1e528ee 44960 llama-tts
""",
    f"llama-{LLAMA_CPP}-bin-ubuntu-arm64.tar.gz": """\
94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d 1078 LICENSE
1cb77ad85b0dfa9a7bc43e8a53f5084d6a323b0b5353d9ab8e4710a024a294d4 245056 ggml-rpc-server
libggml-base.so -> libggml-base.so.0
libggml-base.so.0 -> libggml-base.so.0.27.0
094d810465713b5b7bad2718c4bd884312e6cb3bdae7cfa13e8ff4f958d59bf1 802072 libggml-base.so.0.27.0
801f370ba5d872cfa6aaa5a2cce696153cc51b94d31cfcef53f258c2c0fc87ad 1002088 libggml-cpu-armv8.0_1.so
547f1fe937e31c192a47e16488a318978646b9b05009bed3f72db47bf5a713a0 1068992 libggml-cpu-armv8.2_1.so
4ba86d67010d29da42b61fd21bac405652d641b28ca0470f41d7361dfb6d9f90 1068992 libggml-cpu-armv8.2_2.so
63ecf98e196a06e58e976256f5c839144054a48e5f5f2689b9b86949f15c2017 1003936 libggml-cpu-armv8.2_3.so
8cd090f0ea7c6f8176facf48e183f8402aa4c40a04764aa828b5879a8a182628 1069720 libggml-cpu-armv8.6_1.so
eea821102b3e571eb3ef41a835e2cf8e7f986fac7f694908e441d5c1803ce332 1069720 libggml-cpu-armv8.6_2.so
c5bb9e856d207bc55d3a4ebeaac19d4d6d8e150f18059800d4e80834c551e888 1069816 libggml-cpu-armv9.2_1.so
826288cba28f27c9a32b600c9fb93452ac0f2caad1ea56617ac8005eec75bd41 1069816 libggml-cpu-armv9.2_2.so
1f38aba8b9f512daefd3cb746d9b6183ce70fa92df013dafa160970b14fe1011 337272 libggml-rpc.so
libggml.so -> libggml.so.0
libggml.so.0 -> libggml.so.0.27.0
6be1305cdda55f0001e87fae600f1148b2f0b9c8b3f98f60c33b4fdfe3cfaf64 77528 libggml.so.0.27.0
6f545e915831ed29935e99337065558e0729c81393a0bd8d9ed3911247b0f437 74160 libllama-batched-bench-impl.so
ed57e71fbfd2e38d7b0425a196d8cb87ff77654b5772d760697367a167a6096a 469760 libllama-bench-impl.so
50fb0507728e1c82898aee942970031a4f1e93976879faab8658e50ef6067de4 234520 libllama-cli-impl.so
libllama-common.so -> libllama-common.so.0
libllama-common.so.0 -> libllama-common.so.0.7.0
50d0b0b9ccccc1d270c3dc06a5ed8cdd57af4c71900d5e44543a5e6f4c48723f 5693232 libllama-common.so.0.7.0
ba4653fc6f7f2b9cb01e4fc10f5265e1296267ca65ee63879e525be0966f43f9 168328 libllama-completion-impl.so
d6552bc47bfa1597a98481390961097122ee8f6cf023d5686419dcd311d9b44a 73000 libllama-fit-params-impl.so
af85b675f548517ddb12aa28c089f5108a4035a787ac90e696471e436aa2fa3b 157440 libllama-perplexity-impl.so
6f19f92d1d6039760189ad7298660b97be2e1bc5a98fa7bd2a3e11046f375e57 81160 libllama-quantize-impl.so
cc3a8ff2ca7a2840424634d66367a30323f73fb1228a7c623871874f4c1d1964 6891304 libllama-server-impl.so
libllama.so -> libllama.so.0
libllama.so.0 -> libllama.so.0.7.0
d5568269dbc18479cc7361e2ee516a99b57bfaab4c01e58bc20d22726f6ee6fa 4801520 libllama.so.0.7.0
libmtmd.so -> libmtmd.so.0
libmtmd.so.0 -> libmtmd.so.0.7.0
9c8dd28c13166f934e7d96714c4670b8519929079bc8bacf91b2bf05c5186ac9 1893920 libmtmd.so.0.7.0
45f9b8e541dc992007ce8b44ed0b1100b5ec62f5b418d62a57ab596448e3eeb0 76304 llama
09f20becdca03300c4555159035ee35a89c6592a88cbe0ece2c16586a5c4ebc4 70304 llama-batched-bench
a529fc851ed898cbb9210d52567b7731e856ddeffe9013058577974fe9823379 72448 llama-bench
486568ae9dd8682e160861a129b70f4a5efa73191542ab0cf80674b8b6d4f814 1303168 llama-cli
e7d50fd11ccc28b19d9d9868204455f10a723a78c75e93f44bb158e0dd553c93 70304 llama-completion
80d389805a2eaecf2adb5da7e8d257735f1b6754b78c022780577ddad590e692 70304 llama-fit-params
b4e5891316104e12a491d69c52a7e95faece98fe978ec1caeba9de3830fbfb1c 71432 llama-gemma3-cli
c18d45aca80a99c1e6167c52cf5ad4f1b85ad9a743fd95ae91a7700fe2cb75be 77976 llama-gguf-split
b5e57388e0742aede5d16cf413387d06eea7b8ead8d4b9c7c6e0d9a517e9b43e 228368 llama-imatrix
b4e5891316104e12a491d69c52a7e95faece98fe978ec1caeba9de3830fbfb1c 71432 llama-llava-cli
b4e5891316104e12a491d69c52a7e95faece98fe978ec1caeba9de3830fbfb1c 71432 llama-minicpmv-cli
5092813bb374966a9eca635fe06d7694c45d79effc94edccba02589ef1e44a39 81056 llama-mtmd-cli
daf821130944aa782e23e62a1c7c150017e501c9a10704277bf2adde8fe1030c 76008 llama-mtmd-debug
e014db4ceefbc248dccfe4fb698adbcf41bdda97df6a994d56b914aecf7d9b3c 70304 llama-perplexity
c58a0a9f37401e28fc403302d409acace9493b225378bcb03058397c4c272e0c 72448 llama-quantize
b4e5891316104e12a491d69c52a7e95faece98fe978ec1caeba9de3830fbfb1c 71432 llama-qwen2vl-cli
0f0166a0d36d84a74af171493eb8e7b19a05f1f218d00f0ea6621f501fc4f3f9 75760 llama-results
b319c96bfd668ea1825600415275beaffcf14e76edb303bce521a818b0b00aa5 72448 llama-server
c3c7032f269af64fc72fb3ddb067f1cc35606a4f82ae8f31e97edd201d74057d 74656 llama-tokenize
f9b91171da1275a44155ccbb5dd04ae8ec95d3434fac639cf43581c18315fea2 74696 llama-tts
""",
}
"""What each archive of :data:`_ASSETS` unpacks to (its top folder stripped), one entry per line:
a file as its SHA-256, its size in bytes and its path; a symbolic link as its path, ``->`` and
where it points. Read from the archive whose SHA-256 is the one its release publishes. Keep with
the pin."""
_CONVERTER = """\
8ce4cb7337d65247e77623ee7188cf44d6b90925 17073 conversion/__init__.py
844925dca7be44a648c6011f4ef60e4f6ea0d612 3229 conversion/afmoe.py
843e24a7b9edcb0a981af546cdca426d78688052 6867 conversion/arctic.py
769bdd56780ebf3828ef7c7e35acb0d04fdcd5ef 2550 conversion/baichuan.py
351be1df1758c31a50393dc4fed2723933578d0a 9482 conversion/bailingmoe.py
36b931564927f4eff5354bbe61d9c8341718f00b 14059 conversion/bailingmoe3.py
a5a80f27dad435adacd2e997c7efabfef48a91a1 161230 conversion/base.py
f247154269de60ab0c4ab48adff8212109f651d7 32982 conversion/bert.py
82bcadaf9a69839662e72efcc00d7a52a64c835d 1883 conversion/bitnet.py
9654cd4a0f51b50e561555c81e371aaa508a277c 2983 conversion/bloom.py
8f2065df6634367853236fda5b3e3b3b96160fb1 2436 conversion/chameleon.py
9b902dae30c47eeb4ec229abc32c5285ff29ebce 8437 conversion/chatglm.py
b793d92c8d329c893bc5977d7000a768fc748872 6639 conversion/clef.py
1c7f1129b549ed2511ae1640b3204454ad5c568d 1020 conversion/codeshell.py
13c314441bfaa2663ade2c279367aa64f4f8fe63 1085 conversion/cogvlm.py
0db6eb68afc8bf3a3c52fe35ca0a82f120de6969 9482 conversion/command_r.py
d37ce83e784577082d93ba82398dd101bd0edca1 3689 conversion/dbrx.py
2ccaa92a98efe28131ff95a44f47358a604b8628 9382 conversion/deci.py
817eb76128b6ddeb25c949e203ff20a33c7a2e82 51450 conversion/deepseek.py
ffa3b6db4459cb1370fdbe692fa887190ec968f5 1202 conversion/dots1.py
c7ac2319e243e6edc5e7e90762c1415d6730f7c3 16919 conversion/dots3.py
ace6aa9a13d5de8e50d8c5b28ca7c2573300b62c 2142 conversion/dotsocr.py
14f25404d67f83541ea0d84be57717506cee3cbd 2905 conversion/dream.py
3c4226a2598af81188e5f6f6b549ecc9885ce7b1 8835 conversion/ernie.py
0919d2ffafe8a04df86ca62f46213cab02b79be0 15303 conversion/exaone.py
2c55511a09b428ee8a71db5023823c3890f906dc 2749 conversion/falcon.py
6686f7001c7a2dbe0779e73f00c2129e2c750667 5506 conversion/falcon_h1.py
924d8e784a178fad32e7a21aff02e62688cf5f25 57887 conversion/gemma.py
10f3ef113c4fcec19695e3a5a73c472591f4ba0a 27523 conversion/glm.py
06dff9e4c7f6a8cdd2715ee85bde78b7b1ef9e0b 3319 conversion/gpt2.py
7542ec0ea8df717a434c7195ca88067561cfc450 5976 conversion/gpt_oss.py
0b0e91c4f516c97f41563f0810ac1e61dc98f71d 2949 conversion/gptneox.py
796d37cca269a71e014759cb0f6c5c1342c7615b 38552 conversion/granite.py
b966361d299d1ee017fb9314500241e55eef76c2 5204 conversion/grok.py
f418f18ac407854607134cee9f5e90d666805b5f 4864 conversion/grovemoe.py
3684fe912a15aac73e617fb51e0903e74b3cc711 3802 conversion/hrm_text.py
58dee2ec8bc2415ec057cefd9f949408d0a380e7 22631 conversion/hunyuan.py
358e21fe59ae1448f48e7f1d89f936a7a7b1dd9c 11833 conversion/hy_v4.py
df2668474fe6efb64eed704bbd4944902ac8402d 10991 conversion/internlm.py
799e23f5f58a5ea580e3d34b148b2b0dc9d7c28b 4523 conversion/internvl.py
f3f96c3efd6551e95ace72e1a6a7de3644aa40fe 4180 conversion/jais.py
a2e642cb0168f287fdfc5e82997d778aacbaf297 5055 conversion/jamba.py
0f71ab3cd66b94acdb0f06c63fe61ed14ef3c953 4390 conversion/januspro.py
8122005f5153de40e5a66620a3962e7056d006bd 4966 conversion/k2_horizon.py
70aabb70513bf49ffbf46174b0a4729a0df19928 16673 conversion/kimi_k3.py
697ab1b4a9edfd52e6af80e8ff47d1ab14288f17 11679 conversion/kimi_linear.py
ae60abf3098359ef2c48dfd8f49fde79ff2762a9 7816 conversion/kimivl.py
29e0b3d6b318b73aa7f5c608103b9e3a90ddd271 10564 conversion/laguna.py
72b12445d8ee922c1620480f7a9e9fa1568027c4 14154 conversion/lev.py
113c911168d9d0067d27b3dd2572d68aacbccfee 23298 conversion/lfm2.py
8686fe5c9186887e7472f69d9904b7358dd83bc3 933 conversion/lighton_ocr.py
c03607191a768a5808f5d460f1332802b185e669 7125 conversion/llada.py
41d8c2309281911564ab3604d84a2f30010ef7cc 21362 conversion/llama.py
280e309dd5a14ee4fc19f870525a6b19b986e338 1713 conversion/llama4.py
98a004f986939965b144857e2a53217b232996b6 6141 conversion/llava.py
2e291b8a96187b647b5547cde425e4209d70b561 453 conversion/maincoder.py
8a2a4637529a4f8140836ab089654684f85f96c9 9739 conversion/mamba.py
fb0e87804d53f5ff027921dadc94ab4973268ce0 3588 conversion/maple.py
6bcb81df8cfed8f45fd7c1e80a962b1ee8e697e5 2699 conversion/mellum.py
982594e858cfa6a9ec44f1ad485eb54cf58bb2a1 23497 conversion/mimo.py
937ac033a9144a35a9564bdf0f5c1047ae4e226b 12937 conversion/minicpm.py
aac340c61414a995c6cd06804a5160588c1fc198 12250 conversion/minimax.py
aec22ca3877cb5cd09c99c2b4513da28b5d10ed0 9459 conversion/mistral.py
fee039b353c4c8c6f350e74e474f229b769f7a9b 2419 conversion/mistral3.py
d5d849ff35a6fd05296e3b55ba3bc3bf5dc057ed 2098 conversion/mpt.py
c86b33227366013ad9f9b968f89d4cf7c2bed257 8091 conversion/muse_glimmer.py
a5b269a7a2a76a5ccaf4c6eac7c9201a1f215578 837 conversion/nanbeige.py
c900481943c25332bdfff273bc2f4ada7013b158 40549 conversion/nemotron.py
e6faa1975864870b2be71ec2eae9e9c43e15b6fb 4521 conversion/olmo.py
8863378bbfaad776d235f56a3a3af3913b3d6a12 3724 conversion/openelm.py
3e4c633c18698590c73f97beab48839d3e1172ba 1718 conversion/orion.py
74c76532b5a6b1beb69e58b9b93daa5cf64eb91a 1841 conversion/pangu.py
7d2532067bb0f2053ddc4a31cf493fa9318ad6c8 18221 conversion/phi.py
acd9ce1cf702e8c8d7c6e8e9556b7d737ca7ed52 1408 conversion/pixtral.py
a843e059a11ff2db0c89c1375bd2960e3c908d90 9538 conversion/plamo.py
bca0147e63008dead3f62de80b12a9efa3a83b63 835 conversion/plm.py
1c99e58cfc777eab9f225989c69c0cf1d4d68baa 18948 conversion/pockettts.py
f9cfaf9d3de57d4580ffd599c7908a6d0d368e62 4990 conversion/pplx_decider.py
43d2fb466ffed6096111fb9de43e3c9acbe1f515 49588 conversion/qwen.py
cdb1e0c9b370cd7ebcca42a1104cf77027e756c1 25760 conversion/qwen3tts.py
638bcbb246febe637b4ceed4453f538e31af17c3 18195 conversion/qwen3vl.py
7ca26c2a3399a7423b023e38796e3da375351be5 10101 conversion/qwen4exp.py
579a86a99f57f610d5ce7e5bc302020dba8222d7 9152 conversion/qwenvl.py
d6361512f716b537e652741a36981fe2bb02bc27 3274 conversion/refact.py
e6fa84264efd433e81dd3b3697e5b0b9039a7989 14442 conversion/rwkv.py
fdb3e78da66a96c7926b3972805b15878e9c9e13 1074 conversion/sarashina2.py
73d07b51a341324782039752463877341b9986a7 3517 conversion/smallthinker.py
0cccb8f6f97b3409f2f47f5c7b058c8242140925 2153 conversion/smolvlm.py
44a0bd262e6a53f559445ac925c278042ba0f900 2876 conversion/spark2_5.py
ac3a1ca9e1f1f91ec70703896c4669b87917181d 4024 conversion/stablelm.py
4a726ac36ad9c2e9b74d5661580912dc86c30bc8 982 conversion/starcoder.py
93eb3134e09e578e66a59d720282014a8300dba6 16724 conversion/step3.py
3466ce49da63c84825e7cdc03cfd3810969cdf34 14273 conversion/t5.py
31445243de8bf45c2c1a0537fc501de7eaddd32e 2138 conversion/talkie.py
62819e574d578f2cab46871a342cf57f0c0e1895 9169 conversion/ultravox.py
1e4595fa96a2812ace031ce12ba22eaf9fba4f59 2345 conversion/vllm_d3.py
3e7085f14e50da27b55327f95d48ffbe702bc6f4 5044 conversion/vllm_decision2.py
c9a4b505da93900a72d6503fec09d732a2c57d9e 1772 conversion/wavtokenizer.py
aa3b338802e43dab4dbd63560fa01e15f6d8c764 3909 conversion/xverse.py
e9726107721533a90d8b236c98d61e7393094aff 2931 conversion/youtuvl.py
e09616b190cf124e818d8a740468d4e84086015c 13012 convert_hf_to_gguf.py
76f67efdc6470081b512a8db5bf2b1d4962d9c3c 1072 gguf-py/LICENSE
ca7e09c68184f28b23a35ec7d611ff6ca117433c 3339 gguf-py/README.md
703b782b5fa6672020492918fa498a77f0e96dfa 1626 gguf-py/examples/reader.py
731873a7d666ca5a58dfb95a42bb809fe92fe747 1080 gguf-py/examples/writer.py
243defc4c1ca42d3713017d8902592f54ac849cd 219 gguf-py/gguf/__init__.py
a39d046fe1744aec083e7bf51c830509d788851b 251802 gguf-py/gguf/constants.py
651a81eb828248728f854c85c1a437b52892f275 478 gguf-py/gguf/gguf.py
bf3e083800b01c822989c096f0d875dc750ab022 16321 gguf-py/gguf/gguf_reader.py
cc2bd8e7b3b87df0dd4261fe450682d9551f7fb2 76590 gguf-py/gguf/gguf_writer.py
a39f22321597311ad54d03d360e155ae309ff5fd 12015 gguf-py/gguf/lazy.py
d5836cc68d7a96cd267e70800994bb3cc7bfcad0 39318 gguf-py/gguf/metadata.py
e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 0 gguf-py/gguf/py.typed
80966b6ef1518a45b86745d94eb70d05c3c5490f 64946 gguf-py/gguf/quants.py
31618acfc79eac3d8cd3c8111550f6cf8f21147b 7681 gguf-py/gguf/scripts/gguf_convert_endian.py
8177dff386c7ee1e130ed0a013c2d297ee866439 23104 gguf-py/gguf/scripts/gguf_dump.py
293316afed4e497ce3e426243d9fbd30193f5c30 64438 gguf-py/gguf/scripts/gguf_editor_gui.py
3ef98992197e987d8aefc8fb5f5bf9c787e9d06a 3725 gguf-py/gguf/scripts/gguf_hash.py
c67436bad4af6dfcf662b23aff3d3a5bb1d26257 10231 gguf-py/gguf/scripts/gguf_new_metadata.py
f5809c35c887086f8055e828719041f8ae3ea749 4145 gguf-py/gguf/scripts/gguf_set_metadata.py
63301cc114a9d41bfffbc15c9d68395e68e5232b 143804 gguf-py/gguf/tensor_mapping.py
154351d8ed63c50f8a66cc0bb9152ec020414077 13534 gguf-py/gguf/utility.py
78e90eddc4b3764b4a0d24b09d301ea030a1ba6f 43342 gguf-py/gguf/vocab.py
07e6f7fee82d3da7f870c2ad44969842a54131c2 1296 gguf-py/pyproject.toml
d23ff9cb7380c5e0f9e246398f2ad0bee49e6981 29 gguf-py/tests/__init__.py
98f30a969608320017ab5f67efb3e51044020b06 1271 gguf-py/tests/test_gguf_reader_validation.py
b77c563ff25efddbd958744cf7fbc743a495a083 15628 gguf-py/tests/test_metadata.py
9aa7c4ae2a5e1e84096e2617f9b29baed5eec539 10526 gguf-py/tests/test_quants.py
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
    return _ASSETS.get((platform.system(), platform.machine()))


def tools_published() -> bool:
    """Whether Actuator pins llama.cpp's prebuilt programs for this OS/architecture (:data:`_ASSETS`)."""
    return _asset() is not None


def unpublished() -> str:
    """Why this computer gets no llama.cpp tools from Actuator, as one clause. llama.cpp
    publishes more builds (Windows' among them) than :data:`_ASSETS` pins, and none is fetched
    without its pinned list, so the reason is Actuator's, not llama.cpp's."""
    return (
        "Actuator fetches llama.cpp's tools only on Linux (x86_64 or arm64) and Apple Silicon "
        f"Macs, not yet on {platform.system()} {platform.machine()}"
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
    llama.cpp publishes no build for this platform: whatever is there is the person's own,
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
    llama.cpp publishes no build for)."""
    pinned = _pinned(part)
    if pinned is None:
        return None
    folder = root / part
    if not folder.is_dir():
        return f"{part} is missing"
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
    return None


def download_size() -> int | None:
    """The bytes installing the tools downloads (``0`` when they are here or llama.cpp publishes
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
    return ".exe" if os.name == "nt" else ""


def _has_converter(root: Path) -> bool:
    """Whether ``root`` holds a checked copy of the converter (:func:`_mismatch`)."""
    script = root / "convert" / "convert_hf_to_gguf.py"
    return script.is_file() and _mismatch(root, "convert") is None


def _has_program(root: Path, name: str) -> bool:
    """Whether ``root`` holds the release's program ``name`` in a checked copy of its programs
    (:func:`_mismatch`; the person's own where llama.cpp publishes no build for this platform)."""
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
    """Serialize llama.cpp tool installs into ``target`` across concurrent processes."""
    target.mkdir(parents=True, exist_ok=True)
    lock_path = target / ".llama-install.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        try:
            import fcntl
        except ImportError:
            fcntl = None  # Windows fallback
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _swap_dir(staged: Path, final: Path) -> None:
    """Replace ``final`` with ``staged`` via rename-aside so a crash or error never clobbers
    an existing working install."""
    backup = final.parent / f".{final.name}.old.{os.getpid()}"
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


def _extract_stripped(archive: Path, dest: Path) -> None:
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
    its checked files afresh each time it runs."""
    convert = root / "convert"
    if convert.is_dir():
        for cache in sorted(convert.rglob("__pycache__"), reverse=True):
            shutil.rmtree(cache)
    return root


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
    offline (:func:`offline`, ``asked`` as there), or for the programs a platform llama.cpp
    publishes no build for; the caller then finds the tools missing. Raises ``OSError`` when a
    download or its check fails, or when a copy fails the check and cannot be replaced now, so
    that nothing of it is run."""
    current = locate_tools(
        need_converter=need_converter,
        need_quantize=need_quantize,
        need_imatrix=need_imatrix,
    )
    asks = {"converter": need_converter, "quantize": need_quantize, "imatrix": need_imatrix}
    if _ready(current, **asks):
        return _without_bytecode(current) if need_converter else current
    parts = [
        part
        for part, needed in (("bin", need_quantize or need_imatrix), ("convert", need_converter))
        if needed
    ]
    failed = [
        (root, why)
        for root in _candidates()
        for part in parts
        if (root / part).exists() and (why := _mismatch(root, part)) is not None
    ]
    asset_info = _asset()
    if offline(asked=asked):
        cannot = (
            "offline mode is on (HF_HUB_OFFLINE or ACTUATOR_OFFLINE)"
            if offline(asked=True)
            else "ACTUATOR_NO_AUTO_INSTALL_TOOLS turns their download off"
        )
    elif (need_quantize or need_imatrix) and asset_info is None:
        cannot = unpublished()
    else:
        cannot = None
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

    has_any = _has_converter(current) or _has_quantize(current) or _has_imatrix(current)
    target = _writable_target(failed[0][0] if failed else current if has_any else None)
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
        if _ready(target, **asks):
            return _without_bytecode(target) if need_converter else target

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

"""مولّد تلقائياً — مكتبة einshape لـ APL.

مكتبة einshape للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية einshape، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

EINSHAPE_FUNCS = {
    "ينشاب_تف_ينشاب": "einshape.tf_einshape",
    "ينشاب_جاكس_ينشاب": "einshape.jax_einshape",
    "ينشاب_سرك_باكيند_باكيند": "einshape.src.backend.Backend",
    "ينشاب_سرك_باكيند_باكيند_بدّل": "einshape.src.backend.Backend.transpose",
    "ينشاب_سرك_باكيند_باكيند_برودكاست": "einshape.src.backend.Backend.broadcast",
    "ينشاب_سرك_باكيند_باكيند_ريشاب": "einshape.src.backend.Backend.reshape",
    "ينشاب_سرك_باكيند_باكيند_يكسيك": "einshape.src.backend.Backend.exec",
    "ينشاب_سرك_تينسورفلو_بريبروسيسينج_بريبروسيس": "einshape.src.tensorflow.preprocessing.preprocess",
    "ينشاب_سرك_تينسورفلو_بريبروسيسينج_تيل": "einshape.src.tensorflow.preprocessing.Tile",
    "ينشاب_سرك_تينسورفلو_بريبروسيسينج_تيل_ترانسفورم_شاب": "einshape.src.tensorflow.preprocessing.Tile.transform_shape",
    "ينشاب_سرك_تينسورفلو_بريبروسيسينج_تيل_يكسيكوت": "einshape.src.tensorflow.preprocessing.Tile.execute",
    "ينشاب_سرك_جاكس_جاكس_وبس_ينشاب": "einshape.src.jax.jax_ops.einshape",
    "ينشاب_سرك_مجرد_وبس_بدّل": "einshape.src.abstract_ops.Transpose",
    "ينشاب_سرك_مجرد_وبس_بدّل_ترانسفورم_شاب": "einshape.src.abstract_ops.Transpose.transform_shape",
    "ينشاب_سرك_مجرد_وبس_بدّل_يكسيكوت": "einshape.src.abstract_ops.Transpose.execute",
    "ينشاب_سرك_مجرد_وبس_برودكاست": "einshape.src.abstract_ops.Broadcast",
    "ينشاب_سرك_مجرد_وبس_برودكاست_ترانسفورم_شاب": "einshape.src.abstract_ops.Broadcast.transform_shape",
    "ينشاب_سرك_مجرد_وبس_برودكاست_يكسيكوت": "einshape.src.abstract_ops.Broadcast.execute",
    "ينشاب_سرك_مجرد_وبس_ريشاب": "einshape.src.abstract_ops.Reshape",
    "ينشاب_سرك_مجرد_وبس_ريشاب_ترانسفورم_شاب": "einshape.src.abstract_ops.Reshape.transform_shape",
    "ينشاب_سرك_مجرد_وبس_ريشاب_يكسيكوت": "einshape.src.abstract_ops.Reshape.execute",
    "ينشاب_سرك_مجرد_وبس_شاب_وب": "einshape.src.abstract_ops.ShapeOp",
    "ينشاب_سرك_مجرد_وبس_شاب_وب_ترانسفورم_شاب": "einshape.src.abstract_ops.ShapeOp.transform_shape",
    "ينشاب_سرك_مجرد_وبس_شاب_وب_يكسيكوت": "einshape.src.abstract_ops.ShapeOp.execute",
    "ينشاب_سرك_نومبي_نومبي_وبس_ينشاب": "einshape.src.numpy.numpy_ops.einshape",
    "ينشاب_سرك_وبتيميزير_وبتيميز": "einshape.src.optimizer.optimize",
    "ينشاب_سرك_ينجين_جينيرات_وبس": "einshape.src.engine.generate_ops",
    "ينشاب_نومبي_ينشاب": "einshape.numpy_einshape",
}

EINSHAPE_CONSTS = {
}

IMPORT_MODULES = ['einshape', 'einshape.src.abstract_ops', 'einshape.src.backend', 'einshape.src.engine', 'einshape.src.jax.jax_ops', 'einshape.src.numpy.numpy_ops', 'einshape.src.optimizer', 'einshape.src.tensorflow.preprocessing']
IMPORT_CHECK = r"(?<![\w.])(?:einshape)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

EINSHAPE_HELP = [
    "# einshape - مكتبة einshape للغة APL",
]

_EINSHAPE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _einshape_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in EINSHAPE_CONSTS:
        return EINSHAPE_CONSTS[word]
    if word in EINSHAPE_FUNCS:
        return EINSHAPE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def EINSHAPE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _EINSHAPE_TOKEN.sub(_einshape_replace, text)

"""
Module for defining constants and helper methods
"""

import sys, os, getpass
import re
from random import randint
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

#math / stats:
from math import floor, log
from numpy import sqrt, log2, array, mean, std, isnan, fabs, round
from numpy.random import permutation
import numpy as np
from scipy.stats import zscore, norm, t
try:
    from scipy.sparse import csr_array
except ImportError as e:
    from scipy.sparse import csr_matrix as csr_array
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import statsmodels.stats.multitest as mt

DB_TYPE = "mysql"

MYSQL_CONFIG_FILE = ""
mycnf_file = Path(str(Path.home()) + "/.my.cnf")
if mycnf_file.is_file():
    MYSQL_CONFIG_FILE = str(mycnf_file)

MAX_ATTEMPTS = 5 #max number of times to try a query before exiting
PROGRESS_AFTER_ROWS = 5000 #the number of rows to process between each progress updated
FEATURE_TABLE_PREFIX = 'feats_'
MYSQL_ERROR_SLEEP = 4 #number of seconds to wait before trying a query again (incase there was a server restart
SQLITE_ERROR_SLEEP = 4
MYSQL_BATCH_INSERT_SIZE = 10000 # how many rows are inserted into mysql at a time
MAX_SQL_SELECT = 1000000 # how many rows are selected at a time
VARCHAR_WORD_LENGTH = 36 #length to allocate var chars per words
LOWERCASE_ONLY = True #if the db is case insensitive, set to True
MAX_TO_DISABLE_KEYS = 100000 #number of groups * n must be less than this to disable keys
MAX_SQL_PRINT_CHARS = 512

##Corpus Settings:
DEF_CORPDB = None
DEF_CORPTABLE = None
DEF_CORREL_FIELD = 'user_id'
DEF_MESSAGE_FIELD = 'message'
DEF_MESSAGEID_FIELD = 'message_id'
DEF_ENCODING = 'utf8mb4'
DEF_UNICODE_SWITCH = True
DEF_LEXTABLE = 'wn_O'
DEF_DATE_FIELD = 'updated_time'
DEF_COLLATIONS = {
        'utf8mb4': 'utf8mb4_bin',
        'utf8': 'utf8_general_ci',
        'latin1': 'latin1_swedish_ci',
        'latin2': 'latin2_general_ci',
        'ascii': 'ascii_general_ci',
    }
DEF_MYSQL_ENGINE = 'MYISAM'

##lexInterface settings
DEF_TERM_FIELD = 'term'
DEF_MIN_WORD_FREQ = 1000
DEF_NUM_RAND_MESSAGES = 100
MAX_WRITE_RECORDS = 1000 #maximum number of records to write at a time (for add_terms...)

##Outcome settings
DEF_OUTCOME_TABLE = ''
DEF_OUTCOME_FIELD = ''
DEF_OUTCOME_FIELDS = []
DEF_OUTCOME_CONTROLS = []
DEF_GROUP_FREQ_THRESHOLD = 1000 #min. number of total feature values that the group has, to use it
DEF_SHOW_FEAT_FREQS = True
DEF_MAX_TC_WORDS = 100
DEF_MAX_TOP_TC_WORDS = 15
DEF_TC_FILTER = True
DEF_WEIGHTS = ''
DEF_LOW_VARIANCE_THRESHOLD = 0.0
DEF_OUTPUT_DIR = '.'


##TODO: move elsewhere; quick hack for last minute EMNLP2020
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
class MinScaler(MinMaxScaler, BaseEstimator):
    def fit(self, X, y=None):
        self.minX = X.min()

    def transform(self, X):
        #make sure non-negative
        X = X + (self.minX*-1)
        return X.clip(0)

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self.transform(X)
    

##Feature Settings:
DEF_N = int(1)
DEF_FEAT_NAMES = ['honor']
DEF_MIN_FREQ = int(1) #min frequency per group to keep (don't advise above 1)
DEF_MIN_TOPIC_FREQ = 50 #topic tagclouds note a topic used less than this many (weighted) words in total; the same at any group level
DEF_P_OCC = float(.01) #percentage of groups a feature must appear in, to keep it
DEF_RELIABILITY = 0.30 #--feat_reliability_filter: keep features whose split-half reliability across groups is at least this
DEF_RELIABILITY_SPLITS = None #--feat_reliability_filter: random split-halves averaged; None: enough for RELIABILITY_MAX_SE (from the number of groups)
RELIABILITY_MAX_SPLITS = 6 #--feat_reliability_filter: at most, adding splits while the median standard error over splits is above
RELIABILITY_MAX_SE = 0.1 #--feat_reliability_filter: ... this
RELIABILITY_CHECK_GROUPS = 20 #--feat_reliability_filter: groups whose message n-gram counts are checked against the table
RELIABILITY_CHECK_TOLERANCE = 0.01 #--feat_reliability_filter: warn when more than this share of checked rows differ
DEF_SMOOTH_MIN_WORDS = 50 #--smooth_feats: groups with fewer words have their mu pulled toward the corpus-wide mu
DEF_SMOOTH_MU_RANGE = 10 #--smooth_feats: per-group mu is kept within this factor of the corpus-wide mu
SMOOTH_DENSE_WARN = 10 #--smooth_feats: warn when the dense smoothed table has this many times the rows of the original
# --set_p_occ auto: features must be used by k = max(5, 0.75*sqrt(N)) of the N groups, keeping at most 5*N^0.75
# features (k is raised until they fit). auto_prediction halves k and keeps at most 10*N.
DEF_AUTO_POCC_K_C = 0.75
DEF_AUTO_POCC_K_MIN = 5
DEF_AUTO_POCC_CAP_C = 5
DEF_AUTO_POCC_CAP_EXP = 0.75
DEF_AUTO_PRED_POCC_CAP_C = 10 #auto_prediction keeps at most this many features per group
DEF_AUTO_PRED_POCC_WARN = 200000 #auto_prediction warns when keeping more features than this
AUTO_POCC_MODES = ('auto', 'auto_prediction')
DEF_PMI = 3.0
DEF_MIN_FEAT_SUM = 0 #minimum sum of feature total to keep
DEF_LEXICON_DB = 'dlatk_lexica'
DEF_FEAT_TABLE = 'feat$1gram$messages_en$user_id$16to16$0_01'
DEF_COLLOCTABLE = 'test_collocs'
DEF_COLUMN_COLLOC = "feat"
DEF_COLUMN_PMI_FILTER = "pmi_filter_val"
DEF_P = 0.05 # p value for printing tagclouds
DEF_P_CORR = 'BH' #Benjamini, Hochberg
DEF_P_MAPPING = { # maps old R method names to statsmodel names
        "holm": "holm",
        "hochberg": "simes-hochberg",
        "simes": "simes",
        "hommel": "hommel",
        "bonferroni": "bonferroni",
        "bonf": "bonferroni",
        "BH": "fdr_bh",
        "BY": "fdr_by",
        "fdr": "fdr_bh",
        "sidak": "sidak",
        "holm-sidak": "holm-sidak",
        "simes-hochberg": "simes-hochberg",
        "fdr_bh": "fdr_bh",
        "fdr_by": "fdr_by",
        "fdr_tsbh": "fdr_tsbh",
        "fdr_tsbky": "fdr_tsbky",
    }
DEF_CONF_INT = 0.95
DEF_TOP_MESSAGES = 10

DEF_EMB_MODEL='bert-base-uncased'
DEF_EMB_AGGREGATION=['mean']
DEF_EMB_LAYER_AGGREGATION=['concatenate']
DEF_EMB_LAYERS=[-2]
DEF_SENT_EMB_LAYERS=[-1]
EMB_MAX_TOKENS = 2048 #longest transformer input (with special tokens) if the model takes that many; longer messages are split into overlapping windows
OLD_EMB_MAX_TOKENS = 512 #--add_emb_feat's limit before --emb_max_tokens was added (to warn about the change)
EMB_WINDOW_OVERLAP = 64 #tokens windows aim to overlap by (they start at the sentence boundary closest to it)
DEF_TRANS_WORD_AGGREGATION = ['mean']
GPU_BATCH_SIZE = 32
EMB_BATCH_INPUT_TOKENS = 512 #embedding batches hold at most batch size * this many tokens, so fewer inputs when they are longer
EMB_OPTIONS = ['bert-base-uncased', 'bert-large-uncased', 'bert-base-cased', 'bert-large-cased', 'SpanBERT/spanbert-base-cased', 'SpanBERT/spanbert-large-cased', 
            'allenai/scibert_scivocab_cased', 'allenai/scibert_scivocab_uncased', 'xlnet-base-cased', 'xlnet-large-cased', 'roberta-base', 'roberta-large', 
            'roberta-large-mnli', 'distilroberta-base', 'roberta-base-openai-detector', 'roberta-large-openai-detector', 'distilbert-base-uncased', 
            'distilbert-base-cased', 'distilbert-base-multilingual-cased', 'distilbert-base-cased-distilled-squad', 'albert-base-v2', 'albert-large-v2', 
            'albert-xlarge-v2', 'albert-xxlarge-v2', 'xlm-roberta-base', 'xlm-roberta-large', 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl']
EMB_CLASS = ['bert', 'XLNet', 'Roberta', 'GPT2', 'DistilBert', 'XLMRoberta', 'Albert', 'auto', None]

##Prediction Settings:
DEF_MODEL = 'ridgecv'
DEF_CLASS_MODEL = 'lr'
DEF_COMB_MODELS = ['ridgecv']
DEF_FOLDS = 5
DEF_OUTLIER_THRESHOLD = 2.5
DEF_RP_FEATURE_SELECTION_MAPPING = {
    'magic_sauce': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("3_rpca", WrappedPCA(n_components=max(int(X.shape[0]/(len(self.featureGetters)+0.1)), min(min(50,X.shape[0]), X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',

    'magic_sauce_light': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=100.0)), ("3_rpca", WrappedPCA(n_components=max(int(X.shape[0]/(len(self.featureGetters)+0.3)), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',

    'magic200': 'Pipeline([("1_univariate_select", SelectFwe(alpha=60.0, score_func=f_regression)), ("2_rpca", WrappedPCA(copy=True, iterated_power=3, n_components=200, random_state=42, whiten=False, svd_solver="randomized"))])',

    'k_magic_sauce': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("3_rpca", WrappedPCA(n_components=int(self.n_components), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',
    
    'topic_ngram_ms': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("3_rpca", PCA(n_components=max(int(2*(X.shape[0]*.20)/len(self.featureGetters) if X.shape[1] > 2000 else 2*(X.shape[0]*.75)/len(self.featureGetters)), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',

    'magic_sauce_1pct': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("3_rpca", WrappedPCA(n_components=min(int((X.shape[0]/(len(self.featureGetters)+0.1))*.001), int(X.shape[1]*0.2)), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',

    'topic_ngram_ms': 'Pipeline([("1_mean_value_filter", OccurrenceThreshold(threshold=int(sqrt(X.shape[0]*10000)))), ("2_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("3_rpca", PCA(n_components=max(int(2*(X.shape[0]*.20)/len(self.featureGetters) if X.shape[1] > 2000 else 2*(X.shape[0]*.75)/len(self.featureGetters)), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',

    'ms_old1':'Pipeline([("1_univariate_select", SelectFwe(f_regression, alpha=0.60)), ("2_rpca", RandomizedPCA(n_components=max(min(int(X.shape[1]*.10), int(X.shape[0]/len(self.featureGetters))), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3))])',

    'ms_old2': 'Pipeline([("1_univariate_select", SelectFwe(f_regression, alpha=60.0)), ("2_rpca", RandomizedPCA(n_components=max(min(int(X.shape[1]*.10), int(X.shape[0]/max(1.5,len(self.featureGetters)))), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3))])', 

    'univariatefwe': 'SelectFwe(f_regression, alpha=60.0)',

    'pca': 'PCA(n_components=max(min(int(X.shape[1]*.5), int(X.shape[0]/max(1.5,len(self.featureGetters)))), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized")',
    'k_pca': 'PCA(n_components=int(self.n_components), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized")',
    'k_pca_ppa': 'Pipeline([ ("1_PCA", PCA(n_components=int(self.n_components), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized")), ("2_PPA", PPA()) ])',
    'k_fa': 'FactorAnalysis(n_components=int(self.n_components), random_state=42, iterated_power=3, svd_method="randomized")',
    'k_nmf': 'Pipeline([("1_min", MinScaler()), ("2_nmf", NMF(n_components=int(self.n_components), init="nndsvd", random_state=42))])',
    'none': None,
}
DEF_CP_FEATURE_SELECTION_MAPPING = {
    'magic_sauce': 'Pipeline([("1_univariate_select", SelectFwe(f_classif, alpha=30.0)), ("2_rpca", WrappedPCA(n_components=min(max(min(int(X.shape[1]*.10), int(X.shape[0]/max(1.5,len(self.featureGetters)))), 50), X.shape[1]), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized"))])',
    'univariatefwe': 'SelectFwe(f_classif, alpha=30.0)',
    'univariatefwe30': 'SelectFwe(f_classif, alpha=30.0)',
    'univariatefwe10': 'SelectFwe(f_classif, alpha=10.0)',
    'univariatefwe60': 'SelectFwe(f_classif, alpha=60.0)',
    'pca': 'PCA(n_components=max(min(int(X.shape[1]*.10), int(X.shape[0]/max(1.5,len(self.featureGetters)))), min(50, X.shape[1])), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized")',
    'k_pca': 'PCA(n_components=int(self.n_components), random_state=42, whiten=False, iterated_power=3, svd_solver="randomized")',
    'k_fa': 'FactorAnalysis(n_components=int(self.n_components), random_state=42, iterated_power=3, svd_method="randomized")',
    'k_nmf': 'Pipeline([("1_min", MinScaler()), ("2_nmf", NMF(n_components=int(self.n_components), init="nndsvd", random_state=42))])',
    'none': None,
}
DEFAULT_MAX_PREDICT_AT_A_TIME = 100000
DEFAULT_RANDOM_SEED = 42

##Mediation Settings:
DEF_MEDIATION_BOOTSTRAP = 1000
DEF_OUTCOME_PATH_STARTS = []
DEF_OUTCOME_MEDIATORS = []
DEF_MAX_MED_SUMMARY_SIZE = 10 # maximum number of results to print in summary for each path start / outcome pair

##LDA settings
DEF_LDA_MSG_TABLE = 'messages_en_lda$msgs_en_tok_a30'
DEF_MALLET_PATH = "/opt/mallet/bin/mallet"

##Language filtering settings
AVAILABLE_LANGUAGES = """
Available:  af, am, an, ar, as, az, be, bg, bn, br,
bs, ca, cs, cy, da, de, dz, el, en, eo, es, et, eu,
fa, fi, fo, fr, ga, gl, gu, he, hi, hr, ht, hu, hy,
id, is, it, ja, jv, ka, kk, km, kn, ko, ku, ky, la,
lb, lo, lt, lv, mg, mk, ml, mn, mr, ms, mt, nb, ne,
nl, nn, no, oc, or, pa, pl, ps, pt, qu, ro, ru, rw,
se, si, sk, sl, sq, sr, sv, sw, ta, te, th, tl, tr,
ug, uk, ur, vi, vo, wa, xh, zh, zu"""
DEF_LANG_FILTER_CONF = .80
DEF_SPAM_FILTER = 0.2 # threshold for removing spam users

## Other tools
DEF_TOOLS_PATH = str(Path.home()) + '/dlatk_lib'

DEF_STANFORD_SEGMENTER = DEF_TOOLS_PATH + '/stanford-segmenter/segment.sh'
DEF_STANFORD_POS_MODEL = DEF_TOOLS_PATH + '/stanford-postagger/models/english-bidirectional-distsim.tagger'
DEF_STANFORD_PARSER = DEF_TOOLS_PATH + '/stanford-parser'

##CoreNLP settings
DEF_CORENLP_DIR = DEF_TOOLS_PATH + '/corenlp-python'
DEF_CORENLP_SERVER_COMMAND = './corenlp/corenlp.py'
DEF_CORENLP_PORT = 20202   #default: 20202
#CORE NLP PYTHON SERVER COMMAND (must be running): ./corenlp/corenlp.py -p 20202 -q

DEF_WORDCLOUD_JAR = DEF_TOOLS_PATH + "/wordcloud/ibm-word-cloud.jar"

TAG_RE = re.compile(r'<[^>]+>')
URL_RE = re.compile(r'(?:http[s]?\:\/\/)?(?:[\w\_\-]+\.)+(?:com|net|gov|edu|info|org|ly|be|gl|co|gs|pr|me|cc|us|uk|gd|nl|ws|am|im|fm|kr|to|jp|sg|int|mil|arpa|ac|ad|ae|af|ag|ai|al|am|an|ao|aq|ar|as|at|au|aw|ax|az|ba|bb|bd|be|bf|bg|bh|bi|bj|bm|bn|bo|bq|br|bs|bt|bv|bw|by|bz|bzh|ca|cc|cd|cf|cg|ch|ci|ck|cl|cm|cn|co|cr|cs|cu|cv|cw|cx|cy|cz|dd|de|dj|dk|dm|do|dz|ec|ee|eg|eh|er|es|et|eu|fi|fj|fk|fm|fo|fr|ga|gb|gd|ge|gf|gg|gh|gi|gl|gm|gn|gp|gq|gr|gs|gt|gu|gw|gy|hk|hm|hn|hr|ht|hu|id|ie|il|im|in|io|iq|ir|is|it|je|jm|jo|jp|ke|kg|kh|ki|km|kn|kp|kr|kw|ky|kz|la|lb|lc|li|lk|lr|ls|lt|lu|lv|ly|ma|mc|md|me|mg|mh|mk|ml|mm|mn|mo|mp|mq|mr|ms|mt|mu|mv|mw|mx|my|mz|na|nc|ne|nf|ng|ni|nl|no|np|nr|nu|nz|om|pa|pe|pf|pg|ph|pk|pl|pm|pn|pr|ps|pt|pw|py|qa|re|ro|rs|ru|rw|sa|sb|sc|sd|se|sg|sh|si|sj|sk|sl|sm|sn|so|sr|ss|st|su|sv|sx|sy|sz|tc|td|tf|tg|th|tj|tk|tl|tm|tn|to|tp|tr|tt|tv|tw|tz|ua|ug|uk|us|uy|uz|va|vc|ve|vg|vi|vn|vu|wf|ws|ye|yt|yu|za|zm|zr|zw)+(?:\/[^\s ]+)?')

DEF_TOPIC_LEX_METHOD = 'csv_lik'

PERMA_SORTED = ['P+',
                'P-',
                'E+',
                'E-',
                'R+',
                'R-',
                'M+',
                'M-',
                'A+',
                'A-',
                'ope',
                'con',
                'ext',
                'agr',
                'neu'
                ]

DEF_CENSOR_DICT = {"fuck":"f**k",
        "pussy":"p**sy",
        "bitch":"b**ch",
        "bitches":"b**ches",
        "fuckn":"f**kn",
        "motherfucker":"motherf**ker",
        "fucked":"f**ked",
        "fucking":"f**king",
        "dick":"d**k",
        "dickhead":"d**khead",
        "cock":"c**k",
        "shit":"s**t",
        "bullshit":"bulls**t",
        "fuckin":"f**kin",
        "whore":"w**re",
        "hoe":"h**",
        "hoes":"h**s",
        "nigga":"n**ga",
        "niggas":"n**gas",
        "nigga's":"n**ga's",
        "niggaz":"n**gaz"}
GIGS_OF_MEMORY = 512 #used to determine when to use queries that hold data in memory
CORES = 32 #used to determine multi-processing

POSSIBLE_VALUE_FUNCS = [
    lambda d: 1,
    lambda d: float(d),
    lambda d: sqrt(float(d)),
    lambda d: log(float(d) + 1),
    lambda d: log2(float(d) + 1),
    lambda d: 2*sqrt(d+3/float(8))
]

## PyMallet defaults
DEF_NUM_TOPICS = 100
DEF_NUM_ITERATIONS = 1000
DEF_NUM_STOPWORDS = 50
DEF_ALPHA = 5.0
DEF_BETA = 0.01
DEF_NUM_THREADS = 4
DEF_LANG = 'en'


##Meta settings
DEF_INIT_FILE = 'initFile.ini'
WARNING_STRING = "\n".join(["#"*68, "#"*68, "WARNING: %s", "#"*68, "#"*68])

##########################################################
### Static Module Methods
##
#

def alignDictsAsLists(dict1, dict2):
    """Converts two dictionaries to vectors, where the values are aligned by keys"""
    coFields = frozenset(list(dict1.keys())).intersection(frozenset(list(dict2.keys())))
    list1 = [dict1[c] for c in coFields]
    #list1 = [dict1[c] for c in coFields] #equivalent to above
    list2 = [dict2[c] for c in coFields]
    return (list1, list2)

def alignDictsAsX(X, sparse=False, returnKeyList=False):
    """turns a list of dicts for into a matrix X"""
    keys = frozenset()
    if sparse:
        keys = frozenset([item for sublist in X for item in sublist])  # union X keys
    else:
        keys = frozenset(list(X[0].keys())). intersection(*[list(x.keys()) for x in X[1:]])  # intersect X keys
    keys = list(keys)  # to make sure it stays in order
    if sparse:
        keyToIndex = dict([(keys[i], i) for i in range(len(keys))])
        row = []
        col = []
        data = []
        for c in range(len(X)):
            column = X[c]
            for keyid, value in column.items():
                if keyid in keyToIndex:
                    row.append(keyToIndex[keyid])
                    col.append(c)
                    data.append(value)
        sparseX = csr_array((data, (row, col)))
        if returnKeyList:
            return (sparseX, keys)
        else:
            return (sparseX)
    else:
        listX = [[x[k] for x in X] for k in keys]
        if returnKeyList:
            return (listX, keys)
        else:
            return (listX)

def alignDictsAsXy(X, y):
    """turns a list of dicts for x and a dict for y into a matrix X and vector y"""
    keys = frozenset(list(y.keys()))
    keys = keys.intersection(*[list(x.keys()) for x in X])
    keys = list(keys) #to make sure it stays in order
    listy = [y[k] for k in keys]
    # Order of columns of X is preserved
    listX = [[x[k] for x in X] for k in keys]
    # print type(listy), type(listy[0])
    import decimal
    listy = [float(v) for v in listy] if isinstance(listy,list) and isinstance(listy[0],decimal.Decimal) else listy
    # print type(listy), type(listy[0])
    return (listX, listy)

def bonfPCorrection(tup, numFeats):
    """given tuple with second entry a p value, multiply by num of feats and return"""
    return (tup[0], tup[1]*numFeats) + tup[2:]

def cohensD(x, y):
    """Calculate Cohen's D effect size

    Parameters
    ----------
    x : :obj:`list`
        list of observations
    y : :obj:`list`
        list of class (0 or 1) values for each observation
    """
    x0, x1 = list(), list()
    for i, e in enumerate(y):
        if e > 0:
            x1.append(x[i])
        else:
            x0.append(x[i])
    return (mean(x1) - mean(x0)) / (sqrt((std(x0, ddof=1) ** 2 + std(x1, ddof=1) ** 2) / 2))

def cohensDConfInterval(d, y, percent=DEF_CONF_INT):
    """calculates two sided confidence interval for Cohen's d (conf_interval is for a correlation, r)
    uses the large-sample standard error (Hedges & Olkin): se = sqrt((n1+n2)/(n1*n2) + d^2/(2*(n1+n2)))

    Parameters
    ----------
    d : :obj:`float`
        Cohen's d
    y : :obj:`list`
        list of class (0 or 1) values for each observation (gives the group sizes n1 and n0)
    """
    n1 = sum(1 for e in y if e > 0)
    n0 = len(y) - n1
    if np.isnan(d) or n1 == 0 or n0 == 0:
        return (np.nan, np.nan)
    se = sqrt((n1 + n0) / float(n1 * n0) + d ** 2 / (2.0 * (n1 + n0)))
    return tuple(d + np.array([-1, 1]) * se * norm.ppf((1 + percent) / 2))


def chunks(l, n):
    """Yield successive n-sized chunks from l."""
    for i in range(0, len(l), n):
        yield l[i:i+n]

def conf_interval(r, samp_size, percent=DEF_CONF_INT):
    """calculates two sided confidence interval for pearson correlation coefficient (r)"""
    tup = ()
    if not np.isnan(r):
        z = np.arctanh(r)
        sigma = (1/((samp_size-3)**0.5))
        cint = z + np.array([-1, 1]) * sigma * norm.ppf((1+percent)/2)
        tup = tuple(np.tanh(cint))
    else:
        tup = (np.nan, np.nan)
    return tup

def meanXperY(x, y):
    """find the mean x for each label y"""
    sums = dict()
    counts = dict()
    for i in range(len(x)):
        try:
            sums[y[i]] += x[i]
            counts[y[i]] += 1
        except KeyError:
            sums[y[i]] = x
            counts[y[i]] = 1
    means = dict()
    for yKey in sums:
        means[yKey] = sums[yKey] / float(counts[yKey])
    return means

def fiftyChecks(args):
    Xc, Xend, y, check = args
    np.random.seed()
    lr = LogisticRegression(penalty='l2', C=1000000, fit_intercept=True)
    if Xc is not None:
        r = sum([roc_auc_score(y, lr.fit(newX,y).predict_proba(newX)[:,1]) > check for newX in [np.append(Xc, permutation(Xend), 1) for i in range(50)]])
    else:
        r = sum([roc_auc_score(y, lr.fit(newX,y).predict_proba(newX)[:,1]) > check for newX in [permutation(Xend).reshape(len(Xend),1) for i in range(50)]])
    return r

def getGroupFreqThresh(correl_field=None):
    """set group_freq_thresh based on level of analysis"""
    group_freq_thresh = DEF_GROUP_FREQ_THRESHOLD
    if correl_field:
        if any(field in correl_field.lower() for field in ["mess", "msg"]) or correl_field.lower().startswith("id"):
            group_freq_thresh = 1
        elif any(field in correl_field.lower() for field in ["user", "usr", "auth"]):
            group_freq_thresh = 500
        elif any(field in correl_field.lower() for field in ["county", "cnty", "cty", "fips"]):
            group_freq_thresh = 40000
    return group_freq_thresh

def getMetric(logistic=False, cohensd=False, idp=False, spearman=False, controls=False):
    """Return a string which best represents the metric used in the analysis. String is used in output (csv, wordcloud, etc.)"""
    if logistic:
        metric = 'B'
    elif cohensd:
        metric = 'D'
    elif idp:
        metric = 'R'
    elif spearman:
        metric = 'rho'
    elif controls:
        metric = 'beta'
    else:
        metric = 'r'
    return metric

def permaSortedKey(s):
    if isinstance(s, (list, tuple)):
        s = str(s[0])
    if isinstance (s, (float, int)):
        return s
    return s

def pCorrection(pDict, method=DEF_P_CORR, pLevelsSimes=[0.05, 0.01, 0.001], rDict = None):
    """returns corrected p-values given a dict of [key]=> p-value"""
    method = DEF_P_MAPPING[method]
    pLevelsSimes = list(pLevelsSimes) #copy so it can be popped
    new_pDict = {}
    if method == 'simes':
        n = len(pDict)

        #pDictTuples = [[k, 1 if isnan(float(v)) else v] for k, v in pDict.iteritems()]
        pDictTuples = [[k, v] for k, v in pDict.items()]
        sortDict = rDict if rDict else pDict

        sortedPTuples = sorted(pDictTuples, key=lambda tup: 0 if isnan(sortDict[tup[0]]) else fabs(sortDict[tup[0]]), reverse=True if rDict else False)
        ii = 0
        rejectRest = False
        pMax = pLevelsSimes.pop()
        for ii in range(len(sortedPTuples)):
            if rejectRest:
                sortedPTuples[ii][1] = 1
            else:
                newPValue = sortedPTuples[ii][1] * n / (ii + 1)
                if newPValue < pMax:
                    sortedPTuples[ii][1] = round((pMax - .00001) * pMax, 5)
                else:
                    while len(pLevelsSimes) > 0 and newPValue >= pMax:
                        pMax = pLevelsSimes.pop()
                    if len(pLevelsSimes) == 0:
                        if newPValue < pMax:
                            sortedPTuples[ii][1] = round((pMax - .00001) * pMax, 5)
                        else:
                            rejectRest = True
                            sortedPTuples[ii][1] = 1
                    else:
                        sortedPTuples[ii][1] = round((pMax - .00001) * pMax, 5)
        new_pDict = dict(sortedPTuples)
    else:
        keys = list(pDict.keys())
        reject, pvals_corrected, alphacSidak, alphacBonf  = mt.multipletests(
            pvals=[1 if isnan(p) else p for p in [pDict[k] for k in keys]], method=method)
        i = 0
        for key in keys:
            new_pDict[key] = pvals_corrected[i]
            i+=1
    return new_pDict

def reverseDictDict(d):
    """reverses the order of keys in a dict of dicts"""
    assert isinstance(next(iter(d.values())), dict), 'reverseDictDict not given a dictionary of dictionaries'
    revDict = dict()
    for key1, subd in d.items():
        for key2, value in subd.items():
            if not key2 in revDict:
                revDict[key2] = dict()
            revDict[key2][key1] = value
    return revDict

def rgbColorMix(fromColor, toColor, resolution, randomness = False):
    #fromColor, toColor rgb (255 max) tuple
    #resolution, how many truple to return inbetween
    #(starts at from, but comes up one short of ToColor)
    (fromColor, toColor) = (array(fromColor), array(toColor))
    fromTo = toColor - fromColor #how to get from fromColor to toColor
    fromToInc = fromTo / float(resolution)
    gradientColors = []
    for i in range(resolution):
        gradientColors.append(tuple([int(x) for x in round(fromColor + (i * fromToInc))]))
    if randomness:
        for i in range(len(gradientColors)):
            color = gradientColors[i]
            newcolor = []
            for value in color:
                value += 20 - randint(0, 40)
                value = max(0, min(255, value))
                newcolor.append(value)
            gradientColors[i] = tuple(newcolor)

    return gradientColors

def rowsToColumns(X):
    """Changes each X from being represented in columns to rows """
    return [X[0:, c] for c in range(len(X[0]))]

def stratifiedZScoreybyX0(X, y):
    """zscores based on the means of all unique ys"""
    #TODO: probably faster in vector operations
    #first separate all rows for each y
    X0sToYs = dict()
    for i in range(len(y)):
        try:
            X0sToYs[X[i][0]].append(y[i])
        except KeyError:
            X0sToYs[X[i][0]] = [y[i]]

    #next figure out the mean for x, for each unique y
    meanYforX0s = []
    for ys in X0sToYs.values():
        meanYforX0s.append(mean(ys)) #should turn into a row

    #figure out mean and std-dev for meanXs:
    meanOfMeans = mean(meanYforX0s) #should be a row
    stdDevOfMeans = std(meanYforX0s) #shoudl be a row

    #apply to y:
    newY = []
    for yi in y:
        newY.append((yi - meanOfMeans)/float(stdDevOfMeans))

    return (zscore(X), newY)

def switchColumnsAndRows(X):
    """Toggles X between rows of columns and columns of rows """
    if not isinstance(X, np.ndarray): X = array(X)
    return array([X[0:, c] for c in range(len(X[0]))])

def tupleToStr(tp):
    """Takes in a tuple and returns a string with spaces instead of commas"""
    if isinstance(tp, tuple):
        return ';'.join([tupleToStr(t) for t in tp])
    return tp

def unionDictsMaxOnCollision(d1, d2):
    """unions d1 and 2 always choosing the max between the two on a collision"""
    newD = d1.copy()
    for k2, v2 in d2.items():
        if (not k2 in newD) or v2 > newD[k2]:
            newD[k2] = v2
    return newD

def warn(string, attention=False):
    if attention: string = WARNING_STRING % string
    print(string, file=sys.stderr)

#Local maintenance:
def getReportingInt(reporting_percent, iterable_length):
    return max(1, floor(reporting_percent * iterable_length))

def report(object_description, ii, reporting_int, iterable_length):
    if ii % reporting_int == 0:
        warn("%d out of %d %s processed; %2.2f complete"%(ii, iterable_length, object_description, float(ii)/iterable_length))

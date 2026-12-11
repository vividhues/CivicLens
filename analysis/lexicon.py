"""Small transparent lexicons"""

POSITIVE_WORDS = frozenset(
    """
    good great excellent fantastic wonderful beneficial benefit benefits helpful
    help supports support supportive welcome welcomes appreciated appreciate
    positive effective efficient transparent fair inclusive affordable accessible
    reliable timely improve improved improvement improves strengthen strengthened
    empower empowering success successful useful valuable promising commend
    commendable praise thank thanks happy glad satisfied satisfaction pleased
    hopeful optimistic convenient simple clear equitable sustainable progressive
    robust encouraging relief advantage advantages win better best strong trust
    trusted accountable responsive practical feasible reasonable generous
    necessary important easy faster quick secure safe clean green boost boosts
    protect protects protection inclusive thoughtful well-designed well-designed
    well-targeted targeted progressive fairer smoother easier cheaper
    """.split()
)

NEGATIVE_WORDS = frozenset(
    """
    bad terrible awful horrible poor worse worst harmful harm harms hurt hurts
    damage damages damaging unfair unjust exclusionary exclude excludes excluded
    discrimination discriminatory costly expensive unaffordable inaccessible
    difficult hard complicated complex confusing unclear vague delay delayed
    delays slow inefficient ineffective corruption corrupt leak leakage waste
    wasteful burden burdensome problematic problem problems concern concerns
    worried worry fear afraid risk risks risky fail fails failed failure broken
    crash crashes collapse shortage insufficient inadequate lack lacking lose
    loses loss suffer suffering hardship distress frustration frustrating
    frustrated angry anger disappointed disappointing disappointment unhappy
    dissatisfied protest oppose opposed opposition reject rejected wrong flawed
    flaw flaws loophole loopholes arbitrary biased neglect neglected ignore
    ignored overlooked exclusion inequitable unequal disparity vulnerable
    fragile unsustainable dangerous threat threaten exploit exploitation penalty
    fine harassment bribe bribes middleman middlemen cumbersome tedious
    unrealistic impossible severe serious urgent crisis debt indebted distress
    chaotic mess messy useless pointless tokenism cosmetic hollow betrayal
    destroy destroys destroyed destroying destroyer scrap scrapped scrapping
    conspiracy conspiracies fool fooled fooling protest protests protesting
    difficulty difficulties unavailable pending dormant worsen worsens worsened
    worsening depletion deplete depleted depleting overuse monoculture shortfall
    rejection rejections diluted dilution decline declines declining moneylender
    moneylenders borrow borrowing cliff unfairness inequity deny denied denial
    exclusion excluding exclusionary underfunded unfunded backlog backlogs
    """.split()
)

# Words polarity stronger
STRONG_NEGATIVE_WORDS = frozenset(
    """
    terrible awful horrible worst worse harmful harm harms damage damages damaging
    unfair unjust discrimination discriminatory corruption corrupt scam fraud
    failure fail fails failed crash crashes crashed shortage insufficient
    inadequate loss lose loses suffer suffering hardship distress dangerous
    threat threaten exploitation exploit dangerous exclusion excluded exclude
    deny denied unacceptable destroy destroys destroyed scrap conspiracy
    fool fooled protest depletion deplete depleted worsen worsens worsening
    overuse shortfall injustice rejected rejection neglected overlooked
    inaccessible unaffordable expensive costly difficulty difficulties
    """.split()
)

# Weak positive words
WEAK_POSITIVE_WORDS = frozenset(
    """
    clear easy simple fair better best good important necessary support supports
    supportive useful helpful
    """.split()
)

NEGATION_WORDS = frozenset(
    """
    not no never none nobody nothing neither nor nowhere cannot can't don't
    doesn't didn't won't wouldn't shouldn't isn't aren't wasn't weren't hardly
    barely scarcely lacks lack without fails fail deny denied refuse refused
    """.split()
)

INTENSIFIERS = frozenset(
    """
    very really extremely highly deeply seriously severely incredibly
    exceptionally particularly especially totally completely absolutely
    strongly truly so too massive huge enormous utterly entirely
    """.split()
)

DIMINISHERS = frozenset(
    """
    slightly somewhat mildly marginally partly partially bit little fairly
    relatively rather barely
    """.split()
)

CONTRAST_WORDS = frozenset(
    "but however although though yet nevertheless nonetheless still whereas while".split()
)

EMOTION_WORDS = {
    "anger": frozenset(
        """
        angry anger outrage outraged furious rage unacceptable disgraceful
        shameless betrayal betrayed disgusted disgust hate hostile insult
        insulting absurd ridiculous scandal scandalous corrupt loot looted
        cheat cheated injustice arrogant insulted humiliating unfair unjust
        discrimination discriminatory excluded exclusion deny denied arbitrary
        bribe bribes corruption exploitative exploitation fee fees extortion
        """.split()
    ),
    "fear": frozenset(
        """
        fear afraid scared worry worried anxious anxiety panic threat threaten
        threatening dangerous risk insecure insecurity uncertainty uncertain
        vulnerable helpless dread alarming concern concerned unsafe
        outdated outdated-records lose support loss collapse crisis borrow
        borrowing debt indebted moneylender moneylenders no-record
        """.split()
    ),
    "frustration": frozenset(
        """
        frustrated frustrating frustration annoyed annoying irritating irritation
        tired fed-up hopeless stuck endless repeated delay delays delayed delay
        bureaucratic hassle headache struggle struggling exhausting exhausted
        disappointed disappointment ignored ignored again again pain painful
        exclude excludes excluded exclusion cannot can't lose loses lost
        outdated rigid pending unclear cumbersome tedious difficulty difficulties
        backlog backlogs fail fails failed rejection rejected denied denied
        months late slow inefficient ineffective complicated confusing
        """.split()
    ),
    "hope": frozenset(
        """
        hope hopeful optimistic optimism looking-forward expect expectation
        confident confidence promising bright opportunity potential believe
        trust positive-change encouragement encouraged reassuring welcome
        progressive inclusive reform improve improvement solution fix
        """.split()
    ),
    "joy": frozenset(
        """
        happy glad joyful delighted pleased wonderful excellent fantastic great
        love celebrate celebration grateful thankful appreciate satisfied
        satisfaction smile cheer cheerful thrilled best perfect
        """.split()
    ),
    "sadness": frozenset(
        """
        sad sadness sorrow grief depressed depressing unhappy heartbroken tragic
        tragedy loss distressed distress cry crying despair lonely hurt
        heartbreak painful widow widows hardship suffering
        """.split()
    ),
    "surprise": frozenset(
        """
        surprised surprising shock shocked shocking unexpected astonishing amazed
        disbelief unbelievable startling stunned
        """.split()
    ),
}

SUPPORT_MARKERS = frozenset(
    """
    support supports supportive approve approves welcome welcomes endorse agree
    agrees beneficial appreciate commend positive-step right-direction
    in-favour in-favor necessary needed good-initiative
    """.split()
)

OPPOSE_MARKERS = frozenset(
    """
    oppose opposes opposition reject rejects against withdraw
    protest unacceptable strongly-disagree disagree flawed doomed
    """.split()
)

CONCERN_MARKERS = frozenset(
    """
    concern concerned worried worry risk issue problem gap loophole unclear
    ambiguity fear review reconsider suggest recommend ensure improve address
    """.split()
)

REASON_MARKERS = (
    "because",
    "since",
    "due to",
    "as a result",
    "therefore",
    "thus",
    "hence",
    "which means",
    "so that",
    "the reason",
    "given that",
    "owing to",
    "caused by",
    "leads to",
    "results in",
    "this is why",
    "for this reason",
    "this would",
    "which would",
    "this means",
    "otherwise",
    "to avoid",
    "or else",
    "to make",
    "in order to",
    "to ensure",
    "to reduce",
    "to improve",
    " so ",
)

ALTERNATIVE_MARKERS = (
    "should",
    "could",
    "would",
    "recommend",
    "suggest",
    "instead",
    "alternative",
    "consider",
    "propose",
    "increase",
    "reduce",
    "expand",
    "allow",
    "provide",
    "introduce",
    "modify",
    "revise",
    "ensure",
    "need to",
    "needs",
    "ought to",
    "if the government",
    "if the ministry",
    "a better option",
    "one option",
    "publish",
    "add",
    "cap",
    "link",
    "pair",
    "include",
    "remove",
    "raise",
    "cut",
    "lower",
    "ban",
    "subsidise",
    "subsidize",
    "allocate",
    "invest",
    "waive",
    "exempt",
    "accept",
    "fix",
    "clarify",
    "explain",
    "review",
    "train",
    "create",
    "index",
    "phase",
    "compensate",
    "penalise",
    "penalize",
    "require",
    "maintain",
    "keep",
    "use ",
    "open",
    "hold",
    "start",
    "set up",
    "sample",
    "show",
    "state",
    "mandate",
    "reward",
    "recognise",
    "recognize",
    "extend",
)

TRADEOFF_MARKERS = (
    "however",
    "although",
    "though",
    "while",
    "on the other hand",
    "trade-off",
    "tradeoff",
    "balance",
    "but also",
    "despite",
    "whereas",
    "in contrast",
    "at the same time",
)

EVIDENCE_MARKERS = (
    "data",
    "study",
    "report",
    "survey",
    "evidence",
    "example",
    "according to",
    "research",
    "statistics",
    "percent",
    "%",
    "hectare",
    "hectares",
    "kg",
    "quintal",
    "crore",
    "lakh",
    "rupees",
    "rs.",
    "2024",
    "2025",
    "2026",
)

LOW_INFO_MARKERS = frozenset(
    """
    terrible worst nonsense garbage useless stupid idiotic scam fraud hate
    disgusting pathetic joke rubbish trash bullshit shameful corrupt-fools
    clowns clown incompetent morons idiot fools
    """.split()
)

DOMAIN_TERMS = frozenset(
    """
    eligibility threshold landholding tenant sharecropper patta aadhaar
    subsidy disbursement portal application deadline grievance committee audit
    dashboard transition beneficiary hectare crop fertilizer seed irrigation
    groundwater organic diversification women farmer cooperative panchayat
    district block taluk village urban rural climate drought loan credit
    insurance procurement market price minimum-support-price msp
    """.split()
)

# Sentence clause cues
CLAIM_CUES = (
    "should",
    "must",
    "need to",
    "needs to",
    "ought to",
    "has to",
    "have to",
    "is needed",
    "is required",
    "we request",
    "we demand",
    "policy should",
    "government should",
)

EMOJI_SENTIMENT = {
    "😊": 1.0,
    "🙂": 0.6,
    "😀": 1.0,
    "😃": 1.0,
    "😄": 1.0,
    "👍": 0.8,
    "❤️": 0.9,
    "💚": 0.8,
    "🎉": 0.8,
    "🙏": 0.4,
    "😞": -0.8,
    "😢": -0.9,
    "😡": -1.0,
    "😠": -0.9,
    "👎": -0.8,
    "💔": -0.9,
    "😤": -0.7,
    "😕": -0.4,
    "⚠️": -0.3,
}

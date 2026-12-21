"""Official-source knowledge base used to explain fraud warnings.

The excerpts below were copied from public official pages and checked on
2026-12-21. They are deliberately static: the application does not claim to
scrape or verify the live web. Every finding in the UI points to one of these
specific pages, and the page URL is always shown.

The probability produced by the local classifier and the official-language
findings are separate signals. A phrase match is not proof of fraud.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import re

RETRIEVED = "2026-12-21"


@dataclass(frozen=True)
class OfficialSource:
    key: str
    title: str
    organization: str
    url: str
    published: str
    retrieved: str = RETRIEVED


@dataclass(frozen=True)
class RiskRule:
    key: str
    title: str
    official_quote: str
    source_key: str
    severity: int
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class RiskMatch:
    rule: RiskRule
    start: int
    end: int
    text: str


SOURCES: dict[str, OfficialSource] = {
    "cangzhou_police": OfficialSource(
        key="cangzhou_police",
        title="@所有人，牢记这20个防诈关键词！",
        organization="沧州市公安局（来源：公安部新闻传媒）",
        url="https://gaj.cangzhou.gov.cn/police/c100801/202506/b45f7b62d5614c74829fe6329a195f18.shtml",
        published="2025-06-19",
    ),
    "sanya_police": OfficialSource(
        key="sanya_police",
        title="防范电信网络诈骗要做到“6个一律”“10个凡是”，警惕“48种手段”",
        organization="三亚市公安局",
        url="https://gaj.sanya.gov.cn/gajsite/hygq/201906/87b36b1e8b73418d981baadcf3fe71a9.shtml",
        published="2019-06-23",
    ),
    "shenzhen_police_loan": OfficialSource(
        key="shenzhen_police_loan",
        title="下载了一款贷款APP，让我先交钱再放款，这是诈骗吗？",
        organization="深圳市公安局",
        url="https://ga.sz.gov.cn/gkmlpt/content/13/13061/post_13061266.html",
        published="2026-11-22",
    ),
    "shenzhen_police_warning": OfficialSource(
        key="shenzhen_police_warning",
        title="你知道什么是反诈预警劝阻吗？你接到过预警劝阻电话吗？为什么你会被预警劝阻？",
        organization="深圳市公安局",
        url="https://ga.sz.gov.cn/gkmlpt/content/13/13026/post_13026457.html",
        published="2026-10-16",
    ),
    "fuyang_police_acquaintance": OfficialSource(
        key="fuyang_police_acquaintance",
        title="“老朋友”找你借钱，当心套财骗局！",
        organization="阜阳市公安局（来源：南通市公安局）",
        url="https://gaj.fy.gov.cn/Content/show/1258183.html",
        published="2025-09-15",
    ),
    "jinzhou_police_app": OfficialSource(
        key="jinzhou_police_app",
        title="国家反诈中心APP升级了！你下载了吗？",
        organization="锦州市公安局",
        url="https://gaj.jz.gov.cn/info/1083/22708.htm",
        published="2026-01-05",
    ),
    "hengshui_police_code": OfficialSource(
        key="hengshui_police_code",
        title="市民点击“银行”短信链接受骗 警方提醒勿泄漏个人信息和验证码",
        organization="衡水市公安局（来源：中国警察网）",
        url="http://gaj.hengshui.gov.cn/art/2019/5/14/art_5678_151468.html",
        published="2019-05-14",
    ),
    "report_12321": OfficialSource(
        key="report_12321",
        title="12321网络不良与垃圾信息举报受理中心",
        organization="工业和信息化部委托中国互联网协会设立",
        url="https://www.12321.cn/",
        published="访问日期 2026-12-21",
    ),
}

GENERAL_PRINCIPLE_SOURCE = SOURCES["jinzhou_police_app"]
GENERAL_PRINCIPLE_QUOTE = (
    "防范电信网络诈骗，请牢记“三不一多”原则：未知链接不点击，陌生来电不轻信，"
    "个人信息不透露，转账汇款多核实。"
)


def source(key: str) -> OfficialSource:
    """Look up one of the curated official sources by key."""
    try:
        return SOURCES[key]
    except KeyError as exc:
        raise KeyError(f"Unknown official source: {key}") from exc


# Extra verification tools shown to the reader. They help confirm an identity
# or registration, but a registration or filing does not prove good faith.
VERIFICATION_TOOLS = (
    {
        "name": "国家企业信用信息公示系统",
        "url": "https://www.gsxt.gov.cn/index.html",
        "note": "查询企业、个体工商户的登记信息；能查到登记不代表对方可信。",
    },
    {
        "name": "工信部ICP/IP地址/域名信息备案管理系统",
        "url": "https://beian.miit.gov.cn/",
        "note": "查询网站备案信息；有备案不等于网站不会行骗。",
    },
)

# A negated sentence is normally official advice rather than a scam claim.
# Only an immediately preceding negation is ignored; a distant "不要" in the
# same message must not suppress a real request ("不要告诉家人，把验证码发我").
_NEGATION_PREFIXES = (
    "不要", "请勿", "切勿", "勿", "避免", "谨防", "警惕", "防范",
    "没有", "不存在", "不会", "并非", "不是", "不能", "不可",
)
_RISK_RULES: tuple[RiskRule, ...] = (
    RiskRule(
        key="fake_customer_service",
        title="自称平台或银行客服",
        official_quote=(
            "在您接听可疑来电时进行实时语音语义分析，智能识别“冒充客服退款”、"
            "“冒充公检法”等诈骗话术。"
        ),
        source_key="jinzhou_police_app",
        severity=2,
        pattern=re.compile(
            r"(?:我是|自称|本人是|我们是|这边是)[^。！？.!?；;\n]{0,18}客服"
        ),
    ),
    RiskRule(
        key="safe_account",
        title="要求向所谓“安全账户”转账",
        official_quote=(
            "公检法机关没有所谓的“安全账户”！凡是电话中自称公检法等国家机关工作人员"
            "要求把资金转到指定账户的，或要求提供银行账号、密码、验证码的，都是诈骗！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(r"安全账户|安全账号"),
    ),
    RiskRule(
        key="police_impersonation",
        title="自称公检法并谈及账户、资金或案件",
        official_quote=(
            "凡是电话中自称公检法等国家机关工作人员要求把资金转到指定账户的，"
            "或要求提供银行账号、密码、验证码的，都是诈骗！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(
            r"(?:自称|我是|本人是|我们是|这边是)[^。！？.!?；;\n]{0,10}"
            r"(?:公检法|公安|警察|检察院|法院)[^。！？.!?；;\n]{0,35}"
            r"(?:账户|资金|安全账户|冻结|涉嫌|洗钱|通缉|逮捕|转账|汇款|调查)"
        ),
    ),
    RiskRule(
        key="screen_share",
        title="要求开启屏幕共享或远程控制",
        official_quote=(
            "在未确认对方身份前，切勿随意点击对方发来的下载链接或开启屏幕共享功能，"
            "在涉及资金操作时需格外谨慎。"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(
            r"(?:开启|打开|使用|进行|共享)[^。！？.!?；;\n]{0,8}"
            r"(?:屏幕共享|共享屏幕|远程控制)"
            r"|屏幕共享|共享屏幕|远程控制"
        ),
    ),
    RiskRule(
        key="verification_code_request",
        title="要求提供短信验证码",
        official_quote=(
            "银行卡背面的数字安全码和手机验证码等信息，是重要支付信息，千万不要告诉他人。"
            "……银行工作人员不会向持卡人索取短信验证码，如果有人索要可判定为诈骗，要立即报警。"
        ),
        source_key="hengshui_police_code",
        severity=3,
        pattern=re.compile(
            r"(?:提供|告诉|发给|告知|索要|报|念|转发)"
            r"[^。！？.!?；;\n]{0,18}(?:验证码|校验码|动态码)"
            r"|(?:验证码|校验码|动态码)[^。！？.!?；;\n]{0,12}"
            r"(?:发给我|告诉我|给我|提供|报一下|念一下|发一下|转发)"
        ),
    ),
    RiskRule(
        key="bank_card_password_request",
        title="索要银行卡号、密码或安全码",
        official_quote=(
            "银行卡背面的数字安全码和手机验证码等信息，是重要支付信息，千万不要告诉他人。"
            "尤其是银行卡背面的数字安全码，是持卡人的身份验证信息。"
        ),
        source_key="hengshui_police_code",
        severity=3,
        pattern=re.compile(
            r"(?:提供|告诉|发给|告知|索要|报|念|转发)"
            r"[^。！？.!?；;\n]{0,16}(?:银行卡号|卡号|密码|安全码|CVV|CVC|支付密码)"
            r"|(?:银行卡号|卡号|密码|安全码|CVV|CVC|支付密码)"
            r"[^。！？.!?；;\n]{0,10}(?:发给我|告诉我|给我|提供|报一下|念一下|发一下|转发)"
        ),
    ),
    RiskRule(
        key="million_cover",
        title="以“百万保障”退款、关闭或扣费为由",
        official_quote=(
            "“百万保障”服务是自动开通且完全免费的。……只要接到陌生来电，无论对方以何种"
            "理由引导关闭“百万保障”功能设置，均是诈骗！"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(r"百万保障"),
    ),
    RiskRule(
        key="credit_repair",
        title="声称可以修复征信或消除不良记录",
        official_quote=(
            "个人征信由中国人民银行征信中心统一管理，任何公司和个人都无权删除和修改。"
            "凡是声称可消除不良征信记录的，都是诈骗！"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(
            r"(?:修复|消除|删除|修改|洗白|恢复)[^。！？.!?；;\n]{0,8}"
            r"(?:征信|信用记录)"
            r"|(?:征信|信用记录)[^。！？.!?；;\n]{0,8}"
            r"(?:修复|消除|删除|修改|洗白|恢复)|征信修复"
        ),
    ),
    RiskRule(
        key="brushing",
        title="刷单、返利或先垫付做任务",
        official_quote=(
            "刷单就是诈骗！网络刷单本身就是违法行为！不要轻信网上“高佣金”“先垫付”等"
            "兼职刷单的信息，馅饼之下藏着的是更大的陷阱！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(
            r"刷单|高佣金|做任务|刷手|(?:兼职|任务|返利|佣金)[^。！？.!?；;\n]{0,12}垫付"
            r"|垫付[^。！？.!?；;\n]{0,12}(?:兼职|任务|返利|佣金)"
        ),
    ),
    RiskRule(
        key="unknown_link",
        title="诱导点击未知链接、网站或扫码",
        official_quote=(
            "谨慎对待未知链接和二维码，避免随意点击或扫描，保护个人信息和设备安全，"
            "防止财产遭受损失。"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(
            r"(?:点击|打开|访问|登录|进入)[^。！？.!?；;\n]{0,10}(?:链接|网址|网站)"
            r"|(?:扫码|扫描)[^。！？.!?；;\n]{0,6}(?:二维码|码)"
        ),
    ),
    RiskRule(
        key="unknown_app",
        title="诱导下载不明App或使用小众软件",
        official_quote=(
            "警惕小众聊天软件成为诈骗工具！切勿点击陌生链接下载陌生软件，"
            "如有下载软件需求请通过官方应用市场等正规渠道！"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(
            r"(?:下载|安装)[^。！？.!?；;\n]{0,12}(?:APP|软件|客户端)"
            r"|(?:点击|打开)[^。！？.!?；;\n]{0,12}链接[^。！？.!?；;\n]{0,12}(?:下载|安装)"
            r"|小众聊天软件|小众软件",
            re.IGNORECASE,
        ),
    ),
    RiskRule(
        key="insider_invest",
        title="以“内幕消息、稳赚不赔、高额回报”诱导投资",
        official_quote=(
            "凡是宣称“内幕消息、稳赚不赔、高额回报”的投资理财，都是诈骗！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(r"内幕消息|内部消息|稳赚不赔|稳赚|高额回报|保本高收益"),
    ),
    RiskRule(
        key="points_clear",
        title="以积分清零或积分兑换为由",
        official_quote=(
            "切勿轻信非官方渠道发布的积分清零通知，避免盲目操作落入诈骗陷阱。"
            "面对积分兑换或清零提醒，应直接通过官方客服热线、官方网站或App等正规渠道进行核实。"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(r"积分清零|积分到期|积分兑换|积分即将过期|积分过期"),
    ),
    RiskRule(
        key="delivery_lure",
        title="借快递扫码、领礼品引流",
        official_quote=(
            "不要随意扫描快递里的二维码，遇到邀请进群、转发可领礼品等情况，务必高度警惕！"
        ),
        source_key="cangzhou_police",
        severity=2,
        pattern=re.compile(
            r"快递[^。！？.!?；;\n]{0,25}(?:扫码|二维码|礼品|领奖|加微信|进群)"
            r"|(?:扫码|二维码)[^。！？.!?；;\n]{0,20}快递"
        ),
    ),
    RiskRule(
        key="cash_gold",
        title="要求取现或购买黄金后线下交付",
        official_quote=(
            "凡是要求取出现金或者购买黄金，并通过货运、网约车、邮寄或者跑腿等方式"
            "转交给陌生人的，都是诈骗洗钱手法！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(
            r"(?:取现|取出现金|购买黄金|买黄金)[^。！？.!?；;\n]{0,30}"
            r"(?:交付|邮寄|跑腿|网约车|寄给|交给|送到)"
            r"|(?:邮寄|跑腿|网约车)[^。！？.!?；;\n]{0,25}(?:现金|黄金)"
        ),
    ),
    RiskRule(
        key="gift_card",
        title="要求购买购物卡并提供卡号、密码",
        official_quote=(
            "凡是要求大量购买购物卡并提供卡号和密码的，务必提高警惕！"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(
            r"(?:购买|买)[^。！？.!?；;\n]{0,10}购物卡"
            r"|购物卡[^。！？.!?；;\n]{0,20}(?:卡号|密码|提供|刮开)"
        ),
    ),
    RiskRule(
        key="loan_upfront",
        title="贷款放款前要求缴纳解冻费、保证金或验资费",
        official_quote=(
            "假网络贷款诈骗！记住一个死理：钱没到手就让你先掏“解冻费、保证金、验资费”的，"
            "100%是骗子。"
        ),
        source_key="shenzhen_police_loan",
        severity=3,
        pattern=re.compile(
            r"(?:解冻费|保证金|验资费|手续费|工本费)[^。！？.!?；;\n]{0,18}"
            r"(?:贷款|放款|下款|解冻|提现)"
            r"|(?:贷款|放款|下款)[^。！？.!?；;\n]{0,30}"
            r"(?:解冻费|保证金|验资费|手续费|工本费|先交钱|先收费)"
            r"|放款前[^。！？.!?；;\n]{0,8}(?:收费|交费|交钱)"
        ),
    ),
    RiskRule(
        key="loan_flow",
        title="以“刷流水”为由要求转账",
        official_quote=(
            "“刷流水”是一种违法行为。如在办理相关服务时，遇到对方要求“刷流水”的，"
            "务必提高警惕，切勿向对方指定的账户转账。"
        ),
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(r"刷流水"),
    ),
    RiskRule(
        key="acquaintance_loan",
        title="冒充老同学、老朋友等熟人要求借钱",
        official_quote=(
            "当遇到以“多年未见的老朋友”身份来电或是陌生账号试图添加好友时，"
            "可通过共同熟悉的联系人确认身份是否真实，绝不能在未经核实对方身份真实性的"
            "情况下，随意听信对方的索款要求而向不明账户打款。"
        ),
        source_key="fuyang_police_acquaintance",
        severity=3,
        pattern=re.compile(
            r"(?:我是|自称)[^。！？.!?；;\n]{0,12}(?:老同学|老朋友|熟人|亲戚)"
            r"[^。！？.!?；;\n]{0,30}(?:借钱|借点钱|借款|转账|汇款|垫付)"
            r"|(?:老同学|老朋友|熟人|亲戚)[^。！？.!?；;\n]{0,25}"
            r"(?:借钱|借点钱|借款|转账|汇款|垫付)"
        ),
    ),
    RiskRule(
        key="boss_impersonation",
        title="冒充领导、老板要求汇款",
        official_quote="凡是自称领导（老板）要求汇款的；",
        source_key="sanya_police",
        severity=3,
        pattern=re.compile(
            r"(?:我是|自称)[^。！？.!?；;\n]{0,12}(?:领导|老板)"
            r"[^。！？.!?；;\n]{0,30}(?:转账|汇款|打款|借钱|垫付)"
            r"|(?:领导|老板)[^。！？.!?；;\n]{0,20}(?:要求|让)"
            r"[^。！？.!?；;\n]{0,10}(?:转账|汇款|打款|借钱|垫付)"
        ),
    ),
    RiskRule(
        key="advance_fee",
        title="以中奖、领取补贴为名要求先交钱",
        official_quote="凡是通知中奖、领取补贴要你先交钱的；",
        source_key="sanya_police",
        severity=3,
        pattern=re.compile(
            r"(?:中奖|获奖|领取补贴|补贴|奖金|奖品)"
            r"[^。！？.!?；;\n]{0,30}"
            r"(?:先交|先汇|手续费|税费|保证金|公证费|个人所得税|交钱|缴费)"
            r"|(?:手续费|税费|保证金|公证费|个人所得税)"
            r"[^。！？.!?；;\n]{0,20}(?:中奖|获奖|补贴|奖金|奖品)"
        ),
    ),
    RiskRule(
        key="virtual_currency",
        title="以虚拟货币、币商兑换为名诱导操作",
        official_quote="虚拟货币交易不受法律保护，所谓“兑换虚拟币投资”均为诈骗！",
        source_key="cangzhou_police",
        severity=3,
        pattern=re.compile(r"虚拟货币|虚拟币|USDT|泰达币|币商", re.IGNORECASE),
    ),
)

RISK_RULES: tuple[RiskRule, ...] = _RISK_RULES


def _compact_with_map(text: str) -> tuple[str, list[int]]:
    """Drop whitespace for OCR-robust matching, retaining original indexes."""
    chars: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(text):
        if not char.isspace():
            chars.append(char)
            mapping.append(index)
    return "".join(chars), mapping


def _negated(compact: str, start: int) -> bool:
    prefix = compact[max(0, start - 4):start]
    return any(token in prefix for token in _NEGATION_PREFIXES)


def find_risk_matches(text: str) -> list[RiskMatch]:
    """Return deterministic phrase matches with indexes in the original text."""
    if not isinstance(text, str) or not text.strip():
        return []
    compact, mapping = _compact_with_map(text)
    matches: list[RiskMatch] = []
    for rule in RISK_RULES:
        pos = 0
        while pos <= len(compact):
            found = rule.pattern.search(compact, pos)
            if found is None:
                break
            if found.start() == found.end():
                pos = found.end() + 1
                continue
            if _negated(compact, found.start()):
                # A skipped broad match must not swallow a later request inside
                # it (e.g. "不要告诉家人，把验证码发给我").
                pos = found.start() + 1
                continue
            start = mapping[found.start()]
            end = mapping[found.end() - 1] + 1
            matches.append(RiskMatch(rule=rule, start=start, end=end, text=text[start:end]))
            pos = found.end()
    matches.sort(key=lambda item: (item.start, -item.rule.severity, item.rule.key))
    return matches


def sources_for_matches(matches: Iterable[RiskMatch]) -> list[OfficialSource]:
    """Unique official sources in the order they first appear in the findings."""
    seen: set[str] = set()
    result: list[OfficialSource] = []
    for match in matches:
        if match.rule.source_key in seen:
            continue
        seen.add(match.rule.source_key)
        result.append(SOURCES[match.rule.source_key])
    return result

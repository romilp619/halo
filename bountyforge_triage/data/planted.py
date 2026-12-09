"""Planted findings: fake credentials of known label, written into real npm code.

Every value is generated here and is invalid by construction (random characters, no live account behind it).
A spec pairs a credential kind with its label and the code shapes it appears in; the same code shapes serve every
label of a kind, so the model has to judge the value and its surroundings, not the template.
"""

import base64
import json
import random
import string
from collections.abc import Callable
from dataclasses import dataclass

UP = string.ascii_uppercase
LOW = string.ascii_lowercase
DIG = string.digits
ALNUM = UP + LOW + DIG
HEX = "0123456789abcdef"


def _r(rng: random.Random, alphabet: str, n: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def _b64url(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data, separators=(",", ":")).encode()).decode().rstrip("=")


def _jwt(rng: random.Random, payload: dict) -> str:
    header = _b64url({"alg": "HS256", "typ": "JWT"})
    return f"{header}.{_b64url(payload)}.{_r(rng, ALNUM + '-_', 43)}"


def _placeholder_body(rng: random.Random, alphabet: str, n: int) -> str:
    """A body that fits the format but is plainly not a real key: repeated, sequential or spelled out."""
    style = rng.randrange(5)
    if style == 0:
        return rng.choice("xX0") * n
    if style == 1:
        return (("0123456789abcdef" if alphabet == HEX else "1234567890abcdefghij") * 10)[:n]
    if style == 2:
        word = rng.choice(["YOURKEYHERE", "EXAMPLEKEY", "REPLACEME", "DUMMYTOKEN", "SAMPLEVALUE", "FAKEKEY"])
        return (word * 10)[:n] if alphabet != HEX else ("deadbeef" * 10)[:n]
    if style == 3:
        return ("abc123" * 20)[:n]
    return ("1111222233334444" * 10)[:n]


# ── value makers: (rng) -> value ─────────────────────────────────────────────────────────────────────────────
Maker = Callable[[random.Random], str]

VALUES: dict[str, dict[str, Maker]] = {
    "aws_access_key": {
        "real_secret": lambda r: "AKIA" + _r(r, UP + DIG, 16),
        "test_or_placeholder": lambda r: r.choice(["AKIAIOSFODNN7EXAMPLE", "AKIA" + _placeholder_body(r, UP, 16).upper()]),
    },
    "aws_secret_key": {
        "real_secret": lambda r: _r(r, ALNUM + "/+", 40),
        "test_or_placeholder": lambda r: r.choice(["wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", _placeholder_body(r, ALNUM, 40)]),
    },
    "stripe_secret": {
        "real_secret": lambda r: "sk_live_" + _r(r, ALNUM, r.choice([24, 99])),
        "test_or_placeholder": lambda r: r.choice(
            ["sk_test_" + _r(r, ALNUM, 24), "sk_live_" + _placeholder_body(r, ALNUM, 24)]
        ),
    },
    "stripe_publishable": {
        "public_by_design": lambda r: "pk_live_" + _r(r, ALNUM, r.choice([24, 99])),
        "test_or_placeholder": lambda r: "pk_test_" + _r(r, ALNUM, 24),
    },
    "stripe_webhook": {
        "real_secret": lambda r: "whsec_" + _r(r, ALNUM, 32),
        "test_or_placeholder": lambda r: "whsec_" + _placeholder_body(r, ALNUM, 32),
    },
    "google_key_server": {  # a Google key calling a paid server API (Gemini, Vertex): must not ship to a browser
        "real_secret": lambda r: "AIza" + _r(r, ALNUM + "-_", 35),
        "test_or_placeholder": lambda r: "AIza" + _placeholder_body(r, ALNUM, 35),
    },
    "google_key_browser": {  # Maps / Firebase web keys are meant to sit in client code, restricted by referrer
        "public_by_design": lambda r: "AIza" + _r(r, ALNUM + "-_", 35),
        "test_or_placeholder": lambda r: "AIza" + _placeholder_body(r, ALNUM, 35),
    },
    "github_pat": {
        "real_secret": lambda r: "ghp_" + _r(r, ALNUM, 36),
        "test_or_placeholder": lambda r: "ghp_" + _placeholder_body(r, ALNUM, 36),
    },
    "gitlab_pat": {
        "real_secret": lambda r: "glpat-" + _r(r, ALNUM + "-_", 20),
        "test_or_placeholder": lambda r: "glpat-" + _placeholder_body(r, ALNUM, 20),
    },
    "npm_token": {
        "real_secret": lambda r: "npm_" + _r(r, ALNUM, 36),
        "test_or_placeholder": lambda r: "npm_" + _placeholder_body(r, ALNUM, 36),
    },
    "slack_token": {
        "real_secret": lambda r: f"xoxb-{_r(r, DIG, 12)}-{_r(r, DIG, 13)}-{_r(r, ALNUM, 24)}",
        "test_or_placeholder": lambda r: "xoxb-" + r.choice(["your-bot-token", "0000000000-0000000000000-xxxxxxxxxxxxxxxxxxxxxxxx"]),
    },
    "slack_webhook": {
        "real_secret": lambda r: f"https://hooks.slack.com/services/T{_r(r, UP + DIG, 10)}/B{_r(r, UP + DIG, 10)}/{_r(r, ALNUM, 24)}",
        "test_or_placeholder": lambda r: "https://hooks.slack.com/services/T00000000/B00000000/XXXXXXXXXXXXXXXXXXXXXXXX",
    },
    "discord_webhook": {
        "real_secret": lambda r: f"https://discord.com/api/webhooks/{_r(r, DIG, 19)}/{_r(r, ALNUM + '-_', 68)}",
        "test_or_placeholder": lambda r: "https://discord.com/api/webhooks/123456789012345678/your-webhook-token",
    },
    "telegram_bot": {
        "real_secret": lambda r: f"{_r(r, DIG, 10)}:AA{_r(r, ALNUM + '-_', 33)}",
        "test_or_placeholder": lambda r: "123456789:" + _placeholder_body(r, ALNUM, 35),
    },
    "sendgrid": {
        "real_secret": lambda r: f"SG.{_r(r, ALNUM + '-_', 22)}.{_r(r, ALNUM + '-_', 43)}",
        "test_or_placeholder": lambda r: f"SG.{_placeholder_body(r, ALNUM, 22)}.{_placeholder_body(r, ALNUM, 43)}",
    },
    "mailgun": {
        "real_secret": lambda r: "key-" + _r(r, HEX, 32),
        "test_or_placeholder": lambda r: "key-" + _placeholder_body(r, HEX, 32),
    },
    "sentry_dsn": {  # Sentry documents the DSN as safe to embed in client code
        "public_by_design": lambda r: f"https://{_r(r, HEX, 32)}@o{_r(r, DIG, 6)}.ingest.sentry.io/{_r(r, DIG, 7)}",
        "test_or_placeholder": lambda r: "https://" + _placeholder_body(r, HEX, 32) + "@o0.ingest.sentry.io/0",
    },
    "algolia_admin": {
        "real_secret": lambda r: _r(r, HEX, 32),
        "test_or_placeholder": lambda r: _placeholder_body(r, HEX, 32),
    },
    "algolia_search": {
        "public_by_design": lambda r: _r(r, HEX, 32),
    },
    "supabase_service": {
        "real_secret": lambda r: _jwt(r, {"iss": "supabase", "ref": _r(r, LOW, 20), "role": "service_role", "iat": 1730000000, "exp": 2045576000}),
    },
    "supabase_anon": {
        "public_by_design": lambda r: _jwt(r, {"iss": "supabase", "ref": _r(r, LOW, 20), "role": "anon", "iat": 1730000000, "exp": 2045576000}),
    },
    "jwt_session": {
        "real_secret": lambda r: _jwt(r, {"sub": _r(r, DIG, 9), "role": r.choice(["admin", "user", "service"]), "iat": 1764000000, "exp": 2079000000}),
        "test_or_placeholder": lambda r: "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    },
    "database_url": {
        "real_secret": lambda r: f"postgres://{r.choice(['app', 'api', 'svc'])}_{_r(r, LOW, 4)}:{_r(r, ALNUM, 20)}@{_r(r, LOW, 8)}.{r.choice(['us-east-1.rds.amazonaws.com', 'db.ondigitalocean.com', 'aws.neon.tech'])}:5432/{_r(r, LOW, 6)}",
        "test_or_placeholder": lambda r: r.choice(
            ["postgres://postgres:postgres@localhost:5432/test", "mongodb://user:password@localhost:27017/db", "postgres://USER:PASSWORD@HOST:5432/DATABASE"]
        ),
    },
    "password": {
        "real_secret": lambda r: _r(r, ALNUM + "!@#$%^&*", r.randint(12, 20)),
        "test_or_placeholder": lambda r: r.choice(["changeme", "password123", "your-password", "admin", "secret123", "<password>", "hunter2", "test1234"]),
    },
    "generic_api_key": {
        "real_secret": lambda r: r.choice([_r(r, HEX, 32), _r(r, ALNUM, 40), _r(r, HEX, 64)]),
        "test_or_placeholder": lambda r: r.choice(["YOUR_API_KEY", "your-api-key-here", "<API_KEY>", "INSERT_KEY_HERE", "xxxxxxxxxxxxxxxxxxxx", "test-api-key", "demo-key-123"]),
    },
}


@dataclass(frozen=True)
class Shape:
    """One way a credential shows up in code. `{v}` is the value; `{k}` a property name; `{K}` an env-style name."""

    code: str
    doc: bool = False  # a comment or doc example: in real code these are nearly always placeholders


SHAPES: dict[str, tuple[list[str], list[str], list[Shape]]] = {}
"""kind -> (property names, ENV_NAMES, shapes). Filled by `_kind` below."""

GENERIC_SHAPES = [
    Shape('const {k} = "{v}";'),
    Shape("var {k}='{v}';"),
    Shape('export const {K} = "{v}";'),
    Shape('const config = {{ {k}: "{v}", timeout: 30000 }};'),
    Shape('module.exports = {{ {k}: process.env.{K} || "{v}" }};'),
    Shape('window.__APP_CONFIG__ = {{"{k}":"{v}","env":"production"}};'),
    Shape('this.{k}="{v}",'),
    Shape('n.{k}="{v}";'),
    Shape('{{{k}:"{v}",region:"us-east-1"}}'),
    Shape('const {K} = process.env.{K} ?? "{v}";'),
    Shape('// e.g. {k}: "{v}"', doc=True),
    Shape(' * @example new Client({{ {k}: "{v}" }})', doc=True),
]


def _kind(kind: str, props: list[str], envs: list[str], extra: list[Shape] | None = None, generic: bool = True) -> None:
    SHAPES[kind] = (props, envs, (GENERIC_SHAPES if generic else []) + (extra or []))


_kind("aws_access_key", ["accessKeyId", "aws_access_key_id", "awsAccessKey"], ["AWS_ACCESS_KEY_ID"])
_kind("aws_secret_key", ["aws_secret_access_key", "awsSecretKey", "aws_secret"], ["AWS_SECRET_ACCESS_KEY"])
_kind("stripe_secret", ["secretKey", "stripeSecretKey", "apiKey"], ["STRIPE_SECRET_KEY"], [Shape('const stripe = require("stripe")("{v}");')])
_kind("stripe_publishable", ["publishableKey", "stripeKey", "pk"], ["STRIPE_PUBLISHABLE_KEY"], [Shape('const stripe = Stripe("{v}");'), Shape('loadStripe("{v}")')])
_kind("stripe_webhook", ["webhookSecret", "endpointSecret"], ["STRIPE_WEBHOOK_SECRET"])
_kind(
    "google_key_server",
    # Only names that say "server API": a bare apiKey holding an AIza key reads as a browser key (below).
    ["geminiKey", "geminiApiKey", "translateApiKey"],
    ["GEMINI_API_KEY", "VERTEX_API_KEY"],
    [
        Shape('fetch("https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent?key={v}",'),
        Shape('const genAI = new GoogleGenerativeAI("{v}");'),
        Shape('axios.post(`https://translation.googleapis.com/language/translate/v2?key={v}`'),
    ],
)
_kind(
    "google_key_browser",
    ["apiKey", "mapsKey", "googleMapsApiKey", "firebaseApiKey"],
    ["MAPS_API_KEY", "GOOGLE_MAPS_API_KEY"],
    [
        Shape('<script src="https://maps.googleapis.com/maps/api/js?key={v}&callback=initMap"></script>'),
        Shape('const firebaseConfig = {{ apiKey: "{v}", authDomain: "my-app.firebaseapp.com", projectId: "my-app" }};'),
        Shape('new Loader({{ apiKey: "{v}", version: "weekly", libraries: ["places"] }})'),
    ],
)
_kind("github_pat", ["token", "githubToken", "auth"], ["GITHUB_TOKEN", "GH_TOKEN"], [Shape('const octokit = new Octokit({{ auth: "{v}" }});')])
_kind("gitlab_pat", ["token", "privateToken"], ["GITLAB_TOKEN"])
_kind("npm_token", ["npmToken", "authToken"], ["NPM_TOKEN"], [Shape("//registry.npmjs.org/:_authToken={v}")])
_kind("slack_token", ["slackToken", "botToken", "token"], ["SLACK_BOT_TOKEN"], [Shape('const web = new WebClient("{v}");')])
_kind("slack_webhook", ["webhookUrl", "slackWebhook"], ["SLACK_WEBHOOK_URL"], [Shape('await fetch("{v}", {{ method: "POST", body: JSON.stringify(msg) }});')])
_kind("discord_webhook", ["webhookUrl", "discordWebhook"], ["DISCORD_WEBHOOK"], [Shape('axios.post("{v}", {{ content: text }});')])
_kind("telegram_bot", ["botToken", "telegramToken"], ["TELEGRAM_BOT_TOKEN"], [Shape('const bot = new TelegramBot("{v}", {{ polling: true }});')])
_kind("sendgrid", ["sendgridKey", "apiKey"], ["SENDGRID_API_KEY"], [Shape('sgMail.setApiKey("{v}");')])
_kind("mailgun", ["mailgunKey", "apiKey", "key"], ["MAILGUN_API_KEY"], [Shape('mailgun.client({{ username: "api", key: "{v}" }});')])
_kind("sentry_dsn", ["dsn", "sentryDsn"], ["SENTRY_DSN"], [Shape('Sentry.init({{ dsn: "{v}", tracesSampleRate: 0.1 }});')])
_kind("algolia_admin", ["algoliaAdminKey", "adminApiKey"], ["ALGOLIA_ADMIN_KEY"], [Shape('const client = algoliasearch("{app}", "{v}"); // admin key, used to push records')])
_kind("algolia_search", ["algoliaSearchKey", "searchApiKey"], ["ALGOLIA_SEARCH_KEY"], [Shape('const searchClient = algoliasearch("{app}", "{v}");')])
_kind("supabase_service", ["supabaseServiceKey", "serviceRoleKey"], ["SUPABASE_SERVICE_ROLE_KEY"], [Shape('createClient(SUPABASE_URL, "{v}")')])
_kind("supabase_anon", ["supabaseAnonKey", "anonKey"], ["SUPABASE_ANON_KEY"], [Shape('createClient("https://{app}.supabase.co", "{v}")')])
_kind("jwt_session", ["token", "accessToken", "authToken"], ["ACCESS_TOKEN"], [Shape('headers: {{ Authorization: "Bearer {v}" }}'), Shape('localStorage.setItem("token", "{v}");')])
_kind("database_url", ["databaseUrl", "mongoUri", "connectionString"], ["DATABASE_URL", "MONGO_URI"], [Shape('new Pool({{ connectionString: "{v}" }});'), Shape('mongoose.connect("{v}");')])
_kind("password", ["password", "dbPassword", "adminPassword", "pass"], ["DB_PASSWORD", "ADMIN_PASSWORD"], [Shape('auth: {{ user: "admin", password: "{v}" }}'), Shape('login("admin", {{ password: "{v}" }})')])
_kind("generic_api_key", ["apiKey", "api_key", "apikey", "accessToken"], ["API_KEY", "SERVICE_API_KEY"], [Shape('headers: {{ "X-Api-Key": "{v}" }}')])
_kind("google_oauth_client", ["clientId", "googleClientId"], ["GOOGLE_CLIENT_ID"], [Shape('google.accounts.id.initialize({{ client_id: "{v}", callback: onSignIn }});')])

# ── browser SDK keys: public by design, each with a server-side twin where the vendor has one ──────────────────
def _uuid(r: random.Random) -> str:
    h = _r(r, HEX, 32)
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


VALUES.update(
    {
        "datadog_client_token": {
            "public_by_design": lambda r: "pub" + _r(r, HEX, 32),
            "test_or_placeholder": lambda r: "pub" + _placeholder_body(r, HEX, 32),
        },
        "datadog_api_key": {"real_secret": lambda r: _r(r, HEX, 32)},
        "segment_write_key": {
            "public_by_design": lambda r: _r(r, ALNUM, 32),
            "test_or_placeholder": lambda r: _placeholder_body(r, ALNUM, 32),
        },
        "adyen_client_key": {
            "public_by_design": lambda r: "live_" + _r(r, UP + DIG, 32),
            "test_or_placeholder": lambda r: "test_" + _r(r, UP + DIG, 32),
        },
        "adyen_api_key": {"real_secret": lambda r: "AQE" + _r(r, ALNUM, 12) + "+" + _r(r, ALNUM + "+/", 80) + "="},
        "mapbox_public": {
            "public_by_design": lambda r: "pk.eyJ1Ijoi" + _r(r, ALNUM, 40) + "." + _r(r, ALNUM + "-_", 22),
        },
        "mapbox_secret": {"real_secret": lambda r: "sk.eyJ1Ijoi" + _r(r, ALNUM, 40) + "." + _r(r, ALNUM + "-_", 22)},
        "posthog_project_key": {
            "public_by_design": lambda r: "phc_" + _r(r, ALNUM, 43),
            "test_or_placeholder": lambda r: "phc_" + _placeholder_body(r, ALNUM, 43),
        },
        "posthog_personal_key": {"real_secret": lambda r: "phx_" + _r(r, ALNUM, 43)},
        "mixpanel_token": {"public_by_design": lambda r: _r(r, HEX, 32)},
        "amplitude_key": {"public_by_design": lambda r: _r(r, HEX, 32)},
        "bugsnag_key": {"public_by_design": lambda r: _r(r, HEX, 32)},
        "recaptcha_site_key": {"public_by_design": lambda r: "6L" + _r(r, ALNUM + "-_", 38)},
        "recaptcha_secret": {"real_secret": lambda r: "6L" + _r(r, ALNUM + "-_", 38)},
        "braintree_tokenization_key": {
            "public_by_design": lambda r: f"production_{_r(r, LOW + DIG, 8)}_{_r(r, LOW + DIG, 16)}",
            "test_or_placeholder": lambda r: f"sandbox_{_r(r, LOW + DIG, 8)}_{_r(r, LOW + DIG, 16)}",
        },
        "paypal_client_id": {"public_by_design": lambda r: "A" + _r(r, ALNUM + "-_", 79)},
        "paypal_client_secret": {"real_secret": lambda r: "E" + _r(r, ALNUM + "-_", 79)},
        "launchdarkly_client_id": {"public_by_design": lambda r: _r(r, HEX, 24)},
        "launchdarkly_sdk_key": {"real_secret": lambda r: "sdk-" + _uuid(r)},
        "pusher_key": {"public_by_design": lambda r: _r(r, HEX, 20)},
        "pusher_secret": {"real_secret": lambda r: _r(r, HEX, 20)},
        "vonage_video_key": {"public_by_design": lambda r: _r(r, DIG, 8)},
        "vonage_video_secret": {"real_secret": lambda r: _r(r, HEX, 40)},
    }
)
_kind("datadog_client_token", ["clientToken", "ddClientToken"], ["DD_CLIENT_TOKEN"],
      [Shape('datadogRum.init({{ applicationId: "{app}", clientToken: "{v}", site: "datadoghq.com", service: "web" }});'),
       Shape('datadogLogs.init({{ clientToken: "{v}", site: "datadoghq.eu", forwardErrorsToLogs: true }});')])
_kind("datadog_api_key", ["ddApiKey", "datadogApiKey"], ["DD_API_KEY"],
      [Shape('fetch("https://api.datadoghq.com/api/v1/series", {{ headers: {{ "DD-API-KEY": "{v}" }} }})'),
       Shape('const dd = new v1.MetricsApi(client.createConfiguration({{ authMethods: {{ apiKeyAuth: "{v}" }} }}));')])
_kind("segment_write_key", ["writeKey", "segmentWriteKey", "analyticsWriteKey"], ["SEGMENT_WRITE_KEY"],
      [Shape('analytics.load("{v}");'), Shape('AnalyticsBrowser.load({{ writeKey: "{v}" }})')])
_kind("adyen_client_key", ["clientKey", "adyenClientKey"], ["ADYEN_CLIENT_KEY"],
      [Shape('const checkout = await AdyenCheckout({{ clientKey: "{v}", environment: "live", locale: "en-US" }});')])
_kind("adyen_api_key", ["adyenApiKey", "xApiKey"], ["ADYEN_API_KEY"],
      [Shape('const client = new Client({{ apiKey: "{v}", environment: "LIVE" }}); // checkout API, server key'),
       Shape('headers: {{ "X-API-Key": "{v}" }}, url: "https://checkout-live.adyenpayments.com/checkout/v71/payments"')])
_kind("mapbox_public", ["accessToken", "mapboxToken"], ["MAPBOX_TOKEN"], [Shape('mapboxgl.accessToken = "{v}";')])
_kind("mapbox_secret", ["accessToken", "mapboxSecret"], ["MAPBOX_SECRET_TOKEN"], [Shape('mapboxgl.accessToken = "{v}";')])
_kind("posthog_project_key", ["posthogKey", "apiKey"], ["POSTHOG_KEY"],
      [Shape('posthog.init("{v}", {{ api_host: "https://us.i.posthog.com", person_profiles: "identified_only" }});')])
_kind("posthog_personal_key", ["personalApiKey", "posthogPersonalKey"], ["POSTHOG_PERSONAL_API_KEY"],
      [Shape('headers: {{ Authorization: "Bearer {v}" }}, url: "https://us.posthog.com/api/projects/"')])
_kind("mixpanel_token", ["mixpanelToken", "mixpanelProjectToken"], ["MIXPANEL_TOKEN"],
      [Shape('mixpanel.init("{v}", {{ track_pageview: true, persistence: "localStorage" }});')])
_kind("amplitude_key", ["amplitudeApiKey", "amplitudeKey"], ["AMPLITUDE_API_KEY"],
      [Shape('amplitude.init("{v}", {{ defaultTracking: true }});'), Shape('amplitude.getInstance().init("{v}");')])
_kind("bugsnag_key", ["bugsnagApiKey", "bugsnagKey"], ["BUGSNAG_API_KEY"],
      [Shape('Bugsnag.start({{ apiKey: "{v}", plugins: [new BugsnagPluginReact()] }});')])
_kind("recaptcha_site_key", ["recaptchaSiteKey", "recaptchaKey", "captchaSiteKey"], ["RECAPTCHA_SITE_KEY"],
      [Shape('grecaptcha.execute("{v}", {{ action: "login" }}).then(submit);'),
       Shape('<div class="g-recaptcha" data-sitekey="{v}"></div>')])
_kind("recaptcha_secret", ["recaptchaSecret", "recaptchaSecretKey"], ["RECAPTCHA_SECRET_KEY"],
      [Shape('fetch(`https://www.google.com/recaptcha/api/siteverify?secret={v}&response=${{token}}`)')])
_kind("braintree_tokenization_key", ["authorization", "tokenizationKey"], ["BRAINTREE_TOKENIZATION_KEY"],
      [Shape('braintree.client.create({{ authorization: "{v}" }}, onClient);')])
_kind("paypal_client_id", ["paypalClientId", "paypalClientID"], ["PAYPAL_CLIENT_ID"],
      [Shape('<script src="https://www.paypal.com/sdk/js?client-id={v}&currency=USD"></script>'),
       Shape('loadScript({{ "client-id": "{v}", currency: "EUR" }})')])
_kind("paypal_client_secret", ["clientSecret", "paypalSecret"], ["PAYPAL_CLIENT_SECRET"],
      [Shape('auth: {{ username: PAYPAL_CLIENT_ID, password: "{v}" }}, url: "https://api-m.paypal.com/v1/oauth2/token"')])
_kind("launchdarkly_client_id", ["clientSideId", "ldClientId"], ["LAUNCHDARKLY_CLIENT_ID"],
      [Shape('const ldClient = LDClient.initialize("{v}", {{ kind: "user", key: userId }});')])
_kind("launchdarkly_sdk_key", ["sdkKey", "ldSdkKey"], ["LAUNCHDARKLY_SDK_KEY"],
      [Shape('const client = LaunchDarkly.init("{v}"); // server SDK')])
_kind("pusher_key", ["pusherKey", "pusherAppKey"], ["PUSHER_KEY"],
      [Shape('const pusher = new Pusher("{v}", {{ cluster: "eu", forceTLS: true }});')])
_kind("pusher_secret", ["pusherSecret", "secret"], ["PUSHER_SECRET"],
      [Shape('new Pusher({{ appId: "{app}", key: PUSHER_KEY, secret: "{v}", cluster: "eu" }});')])
_kind("vonage_video_key", ["openTokApiKey", "opentokKey"], ["OPENTOK_API_KEY"],
      [Shape('const session = OT.initSession("{v}", sessionId);'), Shape('openTok:{{apiKey:"{v}"}}')])
_kind("vonage_video_secret", ["apiSecret", "openTokSecret"], ["OPENTOK_API_SECRET"],
      [Shape('const opentok = new OpenTok(OPENTOK_API_KEY, "{v}");')])

# ── false positives: what BountyForge's regexes really catch in UI and library code ──────────────────────────
UI_TEXT = {
    "password": ["Password must be at least 8 characters", "Enter your password", "Forgot password?", "Confirm new password",
                 "Passwords do not match", "Show password", "Your password has been reset", "Choose a strong password"],
    "token": ["Your session token has expired", "Invalid or expired token", "Token copied to clipboard", "Refresh token",
              "Generate new token", "Paste your token here"],
    "secret": ["Secret question", "Show secret", "Secret phrase is required", "Keep this secret safe"],
    "apiKey": ["API key (optional)", "Your API key is invalid", "Copy API key", "Regenerate API key"],
}
FIELD_NAMES = {
    "password": ["password", "new-password", "current-password", "passwordConfirm"],
    "token": ["access_token", "refresh_token", "csrf-token", "x-xsrf-token", "id_token", "token_type"],
    "secret": ["client_secret", "secretKey", "webhook_secret"],
    "apiKey": ["x-api-key", "api_key", "apiKey"],
}


def _fp_value(rng: random.Random, field: str) -> str:
    return rng.choice(UI_TEXT[field] + FIELD_NAMES[field])


for _field, _props in {"password": ["password", "pass"], "token": ["token", "access_token"], "secret": ["secret"], "apiKey": ["apiKey", "api_key"]}.items():
    VALUES[f"ui_{_field}"] = {"false_positive": (lambda f: lambda r: _fp_value(r, f))(_field)}
    _kind(
        f"ui_{_field}",
        _props,
        ["X"],
        [
            Shape('{{{k}:"{v}",type:"text"}}'),
            Shape('i18n.add("en",{{{k}:"{v}",submit:"Continue"}});'),
            Shape('const messages = {{ {k}: "{v}", email: "Email address" }};'),
            Shape('e.{k}="{v}",e.title="Sign in"'),
            Shape('validate: {{ {k}: "{v}" }}'),
            Shape('placeholder: t("auth.{k}"), {k}: "{v}"'),
        ],
        generic=False,
    )

VALUES["log_message"] = {"false_positive": lambda r: r.choice(
    ["Token refreshed", "Invalid password", "auth state changed", "secret rotation scheduled", "key not found in cache", "password reset email sent"]
)}
_kind("log_message", ["x"], ["X"], [Shape('console.log("{v}");'), Shape('console.warn("[auth] {v}", e);'), Shape('console.error("{v}:", err.message);')], generic=False)

VALUES["config_reference"] = {"false_positive": lambda r: r.choice(["e.apiKey", "process.env.API_KEY", "t.token", "n.secret", "options.password"])}
_kind(
    "config_reference",
    ["x"],
    ["X"],
    [Shape("const config = {{ apiKey: {v}, timeout: 3e4 }};"), Shape("settings = {{ token: {v}, retries: 3 }}"), Shape("options = {{auth: {v}, key: r}}")],
    generic=False,
)

# Base64 image and font data: runs of A between header bytes read as AKIA/AIDA access key IDs to the AWS regex.
def _base64_blob(r: random.Random) -> str:
    head = r.choice(["/9j/4AAQSkZJRgABAQAAAQABAAD/2wBD", "iVBORw0KGgoAAAANSUhEUgAAA", "d09GMgABAAAAA"])
    run = r.choice(["AIDA", "AIDAQ", "AKIA"]) + "A" * r.randint(14, 30) + r.choice(["BA", "CA", "AA", "QA"])
    tail = "".join(r.choice(["/8QAH", "RAAAQ", "QDAQE", "AAAAAAAAAAAAAAA", "/xAAd", "EAABB", "y8vLy8vL"]) for _ in range(8))
    return head + _r(r, ALNUM + "+/", 24) + run + tail


VALUES["base64_blob"] = {"false_positive": _base64_blob}
_kind("base64_blob", ["src"], ["X"], [Shape('img.src="data:image/jpeg;base64,{v}";'),
                                      Shape('url(data:font/woff2;base64,{v}) format("woff2")'),
                                      Shape('backgroundImage:"url(data:image/png;base64,{v})"')], generic=False)

# Adyen client-side encryption: an RSA public key (exponent 10001, then the modulus), made to ship in the page.
VALUES["adyen_cse_key"] = {"public_by_design": lambda r: "10001|" + _r(r, "0123456789ABCDEF", 512)}
_kind("adyen_cse_key", ["encryptKey", "cseKey", "adyenEncryptionKey"], ["ADYEN_CSE_KEY"],
      [Shape('adyen:{{environment:"live",merchantAccount:"{app}",encryptKey:"{v}"}}'),
       Shape('const cseInstance = adyenEncrypt.createEncryption("{v}", options);')])

REASONS = {
    ("aws_access_key", "real_secret"): "An AKIA access key ID with a random body, the user half of a live AWS credential.",
    ("aws_access_key", "test_or_placeholder"): "AWS's documented example key or a filler body, not a live key.",
    ("aws_secret_key", "real_secret"): "A 40-character AWS secret access key assigned in code; with the key ID it signs AWS API calls.",
    ("aws_secret_key", "test_or_placeholder"): "AWS's documented example secret or an obvious filler value.",
    ("stripe_secret", "real_secret"): "A Stripe live secret key (sk_live_) in client code; it grants full access to the Stripe account.",
    ("stripe_secret", "test_or_placeholder"): "A Stripe test-mode key or a placeholder body; it cannot move real money.",
    ("stripe_publishable", "public_by_design"): "A Stripe live publishable key (pk_live_), which Stripe intends to be embedded in browser code.",
    ("stripe_publishable", "test_or_placeholder"): "A Stripe test-mode publishable key.",
    ("stripe_webhook", "real_secret"): "A Stripe webhook signing secret (whsec_); with it an attacker can forge webhook events.",
    ("stripe_webhook", "test_or_placeholder"): "A webhook secret with a filler body, not a real signing secret.",
    ("google_key_server", "real_secret"): "A Google API key used to call a paid server API (Gemini or Cloud); anyone holding it can spend the quota.",
    ("google_key_server", "test_or_placeholder"): "A Google API key slot with a filler body.",
    ("google_key_browser", "public_by_design"): "A Google browser key for Maps or Firebase web config, meant to ship in client code and restricted by referrer.",
    ("google_key_browser", "test_or_placeholder"): "A Google API key slot with a filler body.",
    ("github_pat", "real_secret"): "A GitHub personal access token (ghp_) with a random body; it acts as the user on GitHub.",
    ("github_pat", "test_or_placeholder"): "A ghp_ prefix with a repeated or spelled-out body, a placeholder.",
    ("gitlab_pat", "real_secret"): "A GitLab personal access token (glpat-); it grants API access as the user.",
    ("gitlab_pat", "test_or_placeholder"): "A glpat- prefix with a filler body.",
    ("npm_token", "real_secret"): "An npm access token; it can publish packages as the owner.",
    ("npm_token", "test_or_placeholder"): "An npm_ prefix with a filler body.",
    ("slack_token", "real_secret"): "A Slack bot token (xoxb-) with real-shaped IDs; it can read and post in the workspace.",
    ("slack_token", "test_or_placeholder"): "A Slack token placeholder with zeroed or spelled-out parts.",
    ("slack_webhook", "real_secret"): "A Slack incoming-webhook URL with its secret path; anyone can post to the channel with it.",
    ("slack_webhook", "test_or_placeholder"): "Slack's documented example webhook URL with zeroed IDs.",
    ("discord_webhook", "real_secret"): "A Discord webhook URL with its token; anyone can post to the channel with it.",
    ("discord_webhook", "test_or_placeholder"): "A Discord webhook URL with an example ID and token.",
    ("telegram_bot", "real_secret"): "A Telegram bot token (numeric ID, colon, AA-prefixed secret); it controls the bot.",
    ("telegram_bot", "test_or_placeholder"): "A Telegram bot token with a sequential ID and filler secret.",
    ("sendgrid", "real_secret"): "A SendGrid API key (SG.); it can send email as the account.",
    ("sendgrid", "test_or_placeholder"): "A SendGrid key shape with filler segments.",
    ("mailgun", "real_secret"): "A Mailgun private API key (key-); it can send email as the domain.",
    ("mailgun", "test_or_placeholder"): "A Mailgun key shape with a filler body.",
    ("sentry_dsn", "public_by_design"): "A Sentry DSN, which Sentry documents as safe to embed in client code; it only allows sending events.",
    ("sentry_dsn", "test_or_placeholder"): "A Sentry DSN with a filler key and project 0.",
    ("algolia_admin", "real_secret"): "An Algolia admin key, named as such and used to push records; it can modify and delete indices.",
    ("algolia_admin", "test_or_placeholder"): "An Algolia key slot with a filler body.",
    ("algolia_search", "public_by_design"): "An Algolia search-only key, meant for browser search clients.",
    ("supabase_service", "real_secret"): "A Supabase JWT whose payload role is service_role; it bypasses row-level security.",
    ("supabase_anon", "public_by_design"): "A Supabase JWT whose payload role is anon, the key Supabase intends for browsers.",
    ("jwt_session", "real_secret"): "A signed JWT with a far-future expiry and a user or admin role, usable as a live session token.",
    ("jwt_session", "test_or_placeholder"): "The jwt.io sample token (sub 1234567890, John Doe), a documentation example.",
    ("database_url", "real_secret"): "A database connection string with a random password pointing at a hosted database.",
    ("database_url", "test_or_placeholder"): "A connection string with default or placeholder credentials on localhost or template hosts.",
    ("password", "real_secret"): "A random, high-entropy password hardcoded as a credential.",
    ("password", "test_or_placeholder"): "A default or dummy password value, not a real credential.",
    ("generic_api_key", "real_secret"): "A random, high-entropy value assigned as an API key or token.",
    ("generic_api_key", "test_or_placeholder"): "A placeholder value such as YOUR_API_KEY or a dummy string.",
    ("google_oauth_client", "public_by_design"): "A Google OAuth client ID, which is public; the client secret is what must stay private.",
    ("ui_password", "false_positive"): "The matched string is UI text or a field name, not a password.",
    ("ui_token", "false_positive"): "The matched string is UI text or a parameter name, not a token.",
    ("ui_secret", "false_positive"): "The matched string is UI text or a field name, not a secret.",
    ("ui_apiKey", "false_positive"): "The matched string is UI text or a header or field name, not an API key.",
    ("log_message", "false_positive"): "A log message that mentions a credential word; no credential value is present.",
    ("config_reference", "false_positive"): "The config object references a variable, not a literal credential.",
}


REASONS.update(
    {
        ("base64_blob", "false_positive"): "Base64 image or font data in a data: URI; the AWS-looking run of A characters is pixel or glyph bytes, not a key.",
        ("adyen_cse_key", "public_by_design"): "An Adyen client-side encryption key (10001| then an RSA modulus), a public key built to encrypt card data in the browser.",
        ("datadog_client_token", "public_by_design"): "A Datadog RUM/browser-logs client token (pub prefix), built to ship in browser code; it can only send telemetry.",
        ("datadog_client_token", "test_or_placeholder"): "A Datadog client token slot with a filler body.",
        ("datadog_api_key", "real_secret"): "A Datadog API key sent as DD-API-KEY to the Datadog API; it reads and writes account data.",
        ("segment_write_key", "public_by_design"): "A Segment write key passed to analytics.load; Segment ships it in browser code and it only sends events.",
        ("segment_write_key", "test_or_placeholder"): "A Segment write key slot with a filler body.",
        ("adyen_client_key", "public_by_design"): "An Adyen client key (live_ prefix) for the browser checkout; Adyen designs it to be public.",
        ("adyen_client_key", "test_or_placeholder"): "An Adyen test-environment client key.",
        ("adyen_api_key", "real_secret"): "An Adyen server API key (AQE prefix) used against the live checkout API; it can make payments.",
        ("mapbox_public", "public_by_design"): "A Mapbox public token (pk. prefix), meant for map rendering in the browser.",
        ("mapbox_secret", "real_secret"): "A Mapbox secret token (sk. prefix), which must never ship to a browser.",
        ("posthog_project_key", "public_by_design"): "A PostHog project API key (phc_ prefix) for posthog.init; it only ingests events.",
        ("posthog_project_key", "test_or_placeholder"): "A PostHog project key slot with a filler body.",
        ("posthog_personal_key", "real_secret"): "A PostHog personal API key (phx_ prefix) sent as a Bearer token; it can read and change project data.",
        ("mixpanel_token", "public_by_design"): "A Mixpanel project token passed to mixpanel.init, public by design.",
        ("amplitude_key", "public_by_design"): "An Amplitude browser SDK API key passed to amplitude.init, public by design.",
        ("bugsnag_key", "public_by_design"): "A Bugsnag notifier API key in Bugsnag.start; it only reports errors and ships in client code.",
        ("recaptcha_site_key", "public_by_design"): "A reCAPTCHA site key used by grecaptcha in the page; site keys are public.",
        ("recaptcha_secret", "real_secret"): "A reCAPTCHA secret key sent to the siteverify API; it belongs on the server only.",
        ("braintree_tokenization_key", "public_by_design"): "A Braintree tokenization key for the browser client SDK, designed to be public.",
        ("braintree_tokenization_key", "test_or_placeholder"): "A Braintree sandbox tokenization key.",
        ("paypal_client_id", "public_by_design"): "A PayPal client ID in the JS SDK script URL, public by design.",
        ("paypal_client_secret", "real_secret"): "A PayPal client secret used for the OAuth token endpoint; it grants API access to the account.",
        ("launchdarkly_client_id", "public_by_design"): "A LaunchDarkly client-side ID for the browser SDK, public by design.",
        ("launchdarkly_sdk_key", "real_secret"): "A LaunchDarkly server SDK key (sdk- prefix); it exposes all flag rules and must stay server-side.",
        ("pusher_key", "public_by_design"): "A Pusher app key used by the browser client, public by design.",
        ("pusher_secret", "real_secret"): "A Pusher app secret passed to the server library; it can sign and publish events.",
        ("vonage_video_key", "public_by_design"): "A Vonage/OpenTok video API key (numeric project ID) used by OT.initSession in the browser.",
        ("vonage_video_secret", "real_secret"): "A Vonage/OpenTok API secret passed to the server library; it mints session tokens.",
    }
)

def reason_for(kind: str, label: str, doc: bool) -> str:
    reason = REASONS[(kind, label)]
    if doc and label == "test_or_placeholder":
        reason = "Shown in a code comment or doc example. " + reason
    return reason


LABEL_WEIGHTS = (("real_secret", "public_by_design", "test_or_placeholder", "false_positive"), (0.32, 0.18, 0.25, 0.25))


@dataclass
class Plant:
    kind: str
    label: str
    value: str
    snippet: str
    doc: bool


def make_plant(rng: random.Random, kind: str, label: str) -> Plant:
    props, envs, shapes = SHAPES[kind]
    # A value shown as an example in a comment or doc reads as an example; only placeholders go there.
    shape = rng.choice([s for s in shapes if not s.doc or label == "test_or_placeholder"])
    value = VALUES[kind][label](rng)
    snippet = shape.code.format(v=value, k=rng.choice(props), K=rng.choice(envs), app=_r(rng, UP + DIG, 10))
    return Plant(kind=kind, label=label, value=value, snippet=snippet, doc=shape.doc)


def label_mix(rng: random.Random) -> tuple[str, str]:
    """Pick a (kind, label) pair, balancing the four labels before the kinds."""
    by_label: dict[str, list[str]] = {}
    for kind, makers in VALUES.items():
        for label in makers:
            by_label.setdefault(label, []).append(kind)
    label = rng.choices(LABEL_WEIGHTS[0], weights=LABEL_WEIGHTS[1])[0]
    return rng.choice(by_label[label]), label

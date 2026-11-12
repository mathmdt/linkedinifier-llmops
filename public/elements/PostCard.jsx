// Chainlit custom element: a generated post shown as a LinkedIn-style post preview (LinkedOut Loud).
// Props come from app/presentation.py::card_props. Inline styles only: Tailwind classes that are
// not used by Chainlit itself are not compiled.
import { useState } from "react"
import { ThumbsUp, MessageSquareText, Repeat2, Send, Copy, Check, RefreshCw, Globe, Lightbulb } from "lucide-react"

const BLUE = "var(--ti-blue, #0a66c2)"
const COLLAPSED_BLOCKS = 3

const styles = {
  card: {
    maxWidth: 555,
    width: "100%",
    background: "hsl(var(--card))",
    color: "hsl(var(--card-foreground))",
    border: "1px solid hsl(var(--border))",
    borderRadius: 8,
    boxShadow: "0 0 0 1px rgba(0,0,0,0.02), 0 2px 3px rgba(0,0,0,0.05)",
    overflow: "hidden",
  },
  header: { display: "flex", gap: 8, padding: "12px 16px 0", alignItems: "flex-start" },
  avatar: {
    width: 48, height: 48, borderRadius: "50%", background: "#cfd8e3", color: "#3d4a5c",
    display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 600, fontSize: 20, flexShrink: 0,
  },
  name: { fontWeight: 600, fontSize: 14, lineHeight: "20px" },
  degree: { fontWeight: 400, color: "hsl(var(--muted-foreground))" },
  headline: {
    fontSize: 12, color: "hsl(var(--muted-foreground))", lineHeight: "16px",
    whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis",
  },
  meta: { fontSize: 12, color: "hsl(var(--muted-foreground))", display: "flex", alignItems: "center", gap: 4, lineHeight: "16px" },
  follow: {
    display: "flex", alignItems: "center", gap: 2, background: "none", border: "none", color: BLUE,
    fontWeight: 600, fontSize: 14, cursor: "pointer", padding: "2px 4px", flexShrink: 0,
  },
  body: { padding: "8px 16px 4px", fontSize: 14, lineHeight: "20px", position: "relative" },
  block: { margin: "0 0 10px", whiteSpace: "pre-wrap", wordBreak: "break-word" },
  hashtag: { color: BLUE, fontWeight: 600 },
  more: {
    background: "none", border: "none", padding: 0, cursor: "pointer", fontSize: 14,
    color: "hsl(var(--muted-foreground))", fontWeight: 400, float: "right",
  },
  hype: {
    margin: "4px 16px 8px", padding: "8px 10px", borderRadius: 8, background: "hsl(var(--accent))",
    display: "flex", alignItems: "center", gap: 10,
  },
  hypeText: { fontSize: 12, fontWeight: 600, color: "hsl(var(--accent-foreground))", whiteSpace: "nowrap" },
  hypeTrack: { flex: 1, height: 6, borderRadius: 999, background: "hsl(var(--border))", overflow: "hidden" },
  stats: {
    display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 16px 8px",
    fontSize: 12, color: "hsl(var(--muted-foreground))",
  },
  reactions: { display: "flex", alignItems: "center", gap: 4 },
  bubbles: { display: "flex" },
  bubble: (bg, i) => ({
    width: 16, height: 16, borderRadius: "50%", background: bg, fontSize: 9, display: "flex",
    alignItems: "center", justifyContent: "center", marginLeft: i ? -4 : 0, border: "1px solid hsl(var(--card))",
  }),
  actions: {
    display: "flex", borderTop: "1px solid hsl(var(--border))", margin: "0 12px", padding: "4px 0", gap: 2,
  },
  action: (active) => ({
    flex: "1 1 0", display: "flex", alignItems: "center", justifyContent: "center", gap: 6,
    padding: "10px 4px", borderRadius: 4, border: "none", background: "transparent", cursor: "pointer",
    fontSize: 14, fontWeight: 600, color: active ? BLUE : "hsl(var(--muted-foreground))",
  }),
  footer: {
    display: "flex", gap: 8, padding: "10px 16px 12px", borderTop: "1px solid hsl(var(--border))", flexWrap: "wrap",
  },
  primaryButton: {
    display: "flex", alignItems: "center", gap: 6, padding: "6px 16px", borderRadius: 999, border: "none",
    background: BLUE, color: "var(--ti-on-blue, #fff)", fontWeight: 600, fontSize: 14, cursor: "pointer",
  },
  outlineButton: {
    display: "flex", alignItems: "center", gap: 6, padding: "5px 15px", borderRadius: 999,
    border: `1px solid ${BLUE}`, background: "transparent", color: BLUE, fontWeight: 600, fontSize: 14, cursor: "pointer",
  },
}

function formatCount(n) {
  return n >= 1000 ? `${(n / 1000).toFixed(1).replace(".0", "")}K` : String(n)
}

function plural(n, word) {
  return `${formatCount(n)} ${word}${n === 1 ? "" : "s"}`
}

function RichText({ text }) {
  return text.split(/(#\w+)/g).map((part, i) =>
    part.startsWith("#") ? <span key={i} style={styles.hashtag}>{part}</span> : <span key={i}>{part}</span>
  )
}

export default function PostCard() {
  const [expanded, setExpanded] = useState(false)
  const [liked, setLiked] = useState(false)
  const [copied, setCopied] = useState(false)

  const blocks = (props.post || "").split("\n\n").filter(Boolean)
  const visible = expanded ? blocks : blocks.slice(0, COLLAPSED_BLOCKS)
  const initial = (props.author || "You").slice(0, 1).toUpperCase()
  const likes = (props.likes || 0) + (liked ? 1 : 0)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(props.post || "")
      if (props.traceId) callAction({ name: "copied", payload: { traceId: props.traceId } })
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch (e) {
      setCopied(false)
    }
  }

  return (
    <div style={styles.card}>
      <div style={styles.header}>
        <div style={styles.avatar}>{initial}</div>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={styles.name}>{props.author} <span style={styles.degree}>• Author</span></div>
          <div style={styles.headline}>{props.headline}</div>
          <div style={styles.meta}>now • <Globe size={12} /></div>
        </div>
        <button style={styles.follow}>+ Follow</button>
      </div>

      <div style={styles.body}>
        {blocks.length === 0 ? (
          <p style={styles.block}>The muse is silent today… try another fact.</p>
        ) : (
          visible.map((block, i) => (
            <p key={i} style={styles.block}><RichText text={block} /></p>
          ))
        )}
        {!expanded && blocks.length > COLLAPSED_BLOCKS && (
          <div style={{ overflow: "hidden", marginTop: -4 }}>
            <button style={styles.more} onClick={() => setExpanded(true)}>…more</button>
          </div>
        )}
      </div>

      <div style={styles.hype}>
        <Lightbulb size={15} color="hsl(var(--accent-foreground))" />
        <span style={styles.hypeText}>Thought-leadership</span>
        <div style={styles.hypeTrack}>
          <div style={{ width: `${props.hype}%`, height: "100%", background: BLUE, borderRadius: 999 }} />
        </div>
        <span style={styles.hypeText}>{props.hypeLabel} · {props.hype}%</span>
      </div>

      <div style={styles.stats}>
        <div style={styles.reactions}>
          <div style={styles.bubbles}>
            <span style={styles.bubble("#378fe9", 0)}>👍</span>
            <span style={styles.bubble("#df704d", 1)}>❤️</span>
            <span style={styles.bubble("#6dae4f", 2)}>👏</span>
          </div>
          {formatCount(likes)}
        </div>
        <div>{plural(props.comments || 0, "comment")} • {plural(props.reposts || 0, "repost")}</div>
      </div>

      <div style={styles.actions}>
        <button style={styles.action(liked)} onClick={() => setLiked(!liked)}>
          <ThumbsUp size={18} fill={liked ? "currentColor" : "none"} /> Like
        </button>
        <button style={styles.action(false)}><MessageSquareText size={18} /> Comment</button>
        <button style={styles.action(false)}><Repeat2 size={18} /> Repost</button>
        <button style={styles.action(false)}><Send size={18} /> Send</button>
      </div>

      <div style={styles.footer}>
        <button style={styles.primaryButton} onClick={copy}>
          {copied ? <Check size={16} /> : <Copy size={16} />} {copied ? "Copied!" : "Copy post"}
        </button>
        <button style={styles.outlineButton} onClick={() => callAction({ name: "regenerate", payload: { fact: props.fact, traceId: props.traceId } })}>
          <RefreshCw size={16} /> Another version
        </button>
      </div>
    </div>
  )
}

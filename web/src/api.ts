export type Mode = 'bm25' | 'hybrid'
export interface Config {
  query: string
  strategy: Mode
  k: number
  limit: number
  mode: 'demo' | 'remote'
}
export interface Hit {
  id: string
  title: string
  score: number
  bm25_rank: number | null
  concept_rank: number | null
}
export type Step = { turn: number } & (
  | {
      kind: 'decision'
      calls: { id: string; function: { name: string; arguments: string } }[]
      tokens: number | null
    }
  | {
      kind: 'tool'
      name: string
      arguments: string
      id: string
      result: { hits?: Hit[]; error?: string; id?: string; title?: string; text?: string }
    }
  | { kind: 'answer'; text: string; sources: string[]; tokens: number | null }
  | { kind: 'stop'; text: string; reason: string }
)
export interface Sample {
  group: string
  query: string
  target: string
  title: string
  bm25: number | null
  hybrid: number | null
}
export interface Report {
  k: number
  metrics: Record<Mode, { recall: number; mrr: number; hits: number }>
  rows: Sample[]
}
export async function get<T>(path: string): Promise<T> {
  const response = await fetch('/api/' + path)
  if (!response.ok) throw Error('加载失败，请检查本地服务。')
  return response.json()
}

// 一个中文字符可能跨两个网络块。先连续解码字节，再按空行拆事件，最后一段留给下次拼接。
export async function* execute(config: Config, signal: AbortSignal): AsyncGenerator<Step> {
  const response = await fetch('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
    signal,
  })
  if (!response.ok || !response.body)
    throw Error(
      response.status === 400 ? '请配置真实模型后再运行。' : '无法启动，请检查服务与输入。',
    )
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    // 只有 answer 或 stop 才表示正常收尾。提前断流时不能把最后一条工具结果当作答案。
    if (done) throw Error('连接提前中断，请重试。')
    buffer += value
    const frames = buffer.split('\n\n')
    buffer = frames.pop()!
    for (const frame of frames) {
      if (!frame.startsWith('data: ')) continue
      const step: Step = JSON.parse(frame.slice(6))
      yield step
      if (step.kind === 'stop' || step.kind === 'answer') return
    }
  }
}

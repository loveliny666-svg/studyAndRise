<script setup lang="ts">
import { computed, ref, watch, onUnmounted, nextTick } from 'vue'
import {
  Route,
  BrainCircuit,
  Search,
  FileText,
  CheckCheck,
  ChevronRight,
  CodeXml,
  ArrowRight,
  CircleCheck,
  TriangleAlert,
  MessageSquareText,
  Play,
  Pause,
  Box,
  LoaderCircle,
  RotateCcw,
  ShieldAlert,
  Download,
} from '@lucide/vue'
import { exportTrace, type Step, type Config, type Mode } from './api'
const strategyLabels: Record<Mode, string> = {
  bm25: 'BM25',
  hybrid: '概念混合',
  vector: '向量混合',
  rerank: '向量+重排',
}
const props = defineProps<{
  steps: Step[]
  config: Config
  error: string
  running: boolean
  changed: boolean
}>()
const current = ref(0)
const raw = ref(false)
const track = ref<HTMLElement>()
const selected = computed(() => props.steps[current.value])
const last = computed(() => props.steps.at(-1))
const toolCount = computed(() => props.steps.filter((s) => s.kind === 'tool').length)
const playing = ref(false)
const exportError = ref('')
function fmtMs(ms?: number) {
  if (ms == null) return ''
  if (ms < 1) return '<1ms'
  if (ms < 1000) return Math.round(ms) + 'ms'
  return (ms / 1000).toFixed(2) + 's'
}
const totalMs = computed(() => {
  const end = last.value
  if (!props.steps.length) return null
  if (end && (end.kind === 'answer' || end.kind === 'stop') && end.total_ms != null)
    return end.total_ms
  return props.steps.reduce((acc, s) => acc + (s.duration_ms ?? 0), 0)
})
async function downloadTrace() {
  exportError.value = ''
  try {
    const trace = await exportTrace(props.config, props.steps)
    const blob = new Blob([JSON.stringify(trace, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `trace-${trace.trace_id.slice(0, 8)}.json`
    link.click()
    URL.revokeObjectURL(url)
  } catch (e) {
    exportError.value = (e as Error).message
  }
}
let timer: number
function pause() {
  playing.value = false
  clearInterval(timer)
}
function select(index: number) {
  pause()
  current.value = index
  raw.value = false
}
// 回放只移动选中位置。重新执行可能产生费用，也不一定得到相同的工具调用顺序。
function play() {
  if (playing.value) {
    pause()
    return
  }
  select(0)
  playing.value = true
  timer = window.setInterval(() => {
    if (current.value < props.steps.length - 1) current.value++
    if (current.value === props.steps.length - 1) pause()
  }, 1250)
}
onUnmounted(pause)
watch(
  () => [props.steps, props.steps.length],
  () => {
    const n = props.steps.length
    if (!n) {
      select(0)
      return
    }
    // 结束后选中检索步骤，方便把各路名次与下方答案对照。中止时优先展示停止原因。
    const search = props.steps.findIndex((s) => s.kind === 'tool' && s.name === 'search_notes')
    select(last.value?.kind === 'answer' && search >= 0 ? search : n - 1)
  },
  { immediate: true },
)
watch(current, async (i) => {
  // 新事件可能刚把节点追加到数组里。等 Vue 更新完页面，才能量到节点的真实位置。
  await nextTick()
  const bar = track.value
  if (!bar) return
  const node = bar.querySelectorAll('button')[i]
  if (node && bar.scrollWidth > bar.clientWidth)
    bar.scrollLeft = node.offsetLeft - (bar.clientWidth - node.offsetWidth) / 2
})
function meta(step: Step) {
  if (step.kind === 'decision') return { icon: BrainCircuit, label: '模型决策', tone: 'blue' }
  if (step.kind === 'tool') {
    if (step.name === 'search_notes') return { icon: Search, label: '检索笔记', tone: 'violet' }
    if (step.name === 'read_note') return { icon: FileText, label: '读取原文', tone: 'violet' }
    return { icon: Box, label: '调用工具', tone: 'violet' }
  }
  if (step.kind === 'retry') return { icon: RotateCcw, label: '等待重试', tone: 'amber' }
  if (step.kind === 'guard') return { icon: ShieldAlert, label: '引用守卫', tone: 'amber' }
  if (step.kind === 'stop') return { icon: TriangleAlert, label: '运行中止', tone: 'amber' }
  return { icon: CheckCheck, label: '输出答案', tone: 'green' }
}
</script>

<template>
  <section class="trace">
    <div class="card">
      <div class="panelTitle traceHead">
        <h2><Route />执行轨迹</h2>
        <span v-if="running" class="badge blue"><LoaderCircle class="spin" />运行中</span>
        <span v-else-if="last?.kind === 'answer'" class="badge green"><CircleCheck />已完成</span>
        <span v-else class="badge amber">已中止</span>
        <div class="spacer"></div>
        <button class="plain" :disabled="!steps.length || running" @click="downloadTrace">
          <Download />导出 Trace
        </button>
        <button class="plain replay" :disabled="steps.length < 2 || running" @click="play">
          <component :is="playing ? Pause : Play" />{{ playing ? '暂停' : '回放' }}
        </button>
      </div>
      <div v-if="exportError" class="notice">{{ exportError }}</div>
      <div v-if="changed" class="notice">
        配置已更改，下方仍展示上次运行结果。点击「运行实验」更新。
      </div>
      <div class="graph" ref="track">
        <template v-for="(step, i) in steps" :key="i">
          <span v-if="i" class="connector"><ChevronRight /></span>
          <button
            :aria-pressed="current === i"
            :class="['node', meta(step).tone]"
            @click="select(i)"
          >
            <span class="stepIcon"><component :is="meta(step).icon" /></span>
            <b>{{ meta(step).label }}</b>
            <small>第 {{ step.turn }} 轮{{ step.duration_ms != null ? ' · ' + fmtMs(step.duration_ms) : '' }}</small>
          </button>
        </template>
        <span v-if="!steps.length" class="waiting">{{
          running ? '等待模型返回…' : '没有可用的步骤'
        }}</span>
      </div>
      <div class="stats">
        <span>{{ config.mode === 'demo' ? '本地演示' : '真实模型' }}</span>
        <span>{{ strategyLabels[config.strategy] }} · Top {{ config.k }}</span>
        <span v-if="config.injection">样本 {{ config.injection }}</span>
        <span v-if="config.guard">已开护栏</span>
        <div class="spacer"></div>
        <span
          >轮次 <b>{{ last?.turn ?? 0 }} / {{ config.limit }}</b></span
        >
        <span
          >工具调用 <b>{{ toolCount }}</b></span
        >
        <span v-if="totalMs != null"
          >耗时 <b>{{ fmtMs(totalMs) }}</b></span
        >
        <span v-if="last?.kind === 'answer' && last.tokens != null"
          >Tokens <b>{{ last.tokens }}</b></span
        >
      </div>
    </div>
    <div class="card inspector" v-if="selected">
      <div class="panelTitle">
        <h2>
          <span class="num">{{ String(current + 1).padStart(2, '0') }}</span
          >{{ meta(selected).label }}
        </h2>
        <code v-if="selected.kind === 'tool'">{{ selected.name }}</code>
        <div class="spacer"></div>
        <span class="mini" v-if="selected.duration_ms != null"
          >{{ selected.duration_ms.toFixed(2) }} ms</span
        >
        <button class="plain" :aria-pressed="raw" @click="raw = !raw">
          <CodeXml />{{ raw ? '返回概览' : 'JSON' }}
        </button>
      </div>
      <pre v-if="raw">{{ JSON.stringify(selected, null, 2) }}</pre>
      <div v-else-if="selected.kind === 'decision'">
        <p>
          第 {{ selected.turn }} 轮请求执行 {{ selected.calls.length }} 个工具。执行结果将按调用 ID
          逐个返回。
        </p>
        <pre v-for="call in selected.calls" :key="call.id"
          >{{ call.function.name }}  {{ call.function.arguments }}</pre
        >
      </div>
      <template v-else-if="selected.kind === 'tool'">
        <div v-if="selected.result.hits">
          <p class="queryLine">{{ config.mode === 'demo' ? config.query : selected.arguments }}</p>
          <div v-if="selected.result.hits.length" class="tableWrap">
            <table class="rankTable">
              <thead>
                <tr>
                  <th>候选笔记</th>
                  <th>BM25 名次</th>
                  <th v-if="config.strategy === 'hybrid'">概念名次</th>
                  <th v-if="config.strategy === 'vector' || config.strategy === 'rerank'">
                    向量名次
                  </th>
                  <th v-if="config.strategy === 'rerank'">RRF 名次</th>
                  <th>
                    {{
                      config.strategy === 'bm25'
                        ? 'BM25'
                        : config.strategy === 'rerank'
                          ? '重排'
                          : 'RRF'
                    }}
                    得分
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="h in selected.result.hits" :key="h.id">
                  <td>
                    <span class="docid">{{ h.id }}</span
                    >{{ h.title }}
                  </td>
                  <td>{{ h.bm25_rank ?? '—' }}</td>
                  <td v-if="config.strategy === 'hybrid'">{{ h.concept_rank ?? '—' }}</td>
                  <td v-if="config.strategy === 'vector' || config.strategy === 'rerank'">
                    {{ h.vector_rank ?? '—' }}
                  </td>
                  <td v-if="config.strategy === 'rerank'">{{ h.rrf_rank ?? '—' }}</td>
                  <td>
                    <b>{{ h.score.toFixed(4) }}</b>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-else>没有命中笔记。可以尝试输入「重启」「背压」等关键词。</p>
          <p
            v-if="
              selected.result.hits.length > 1 &&
              selected.result.hits[0].score === selected.result.hits[1].score
            "
            class="tie"
          >
            首位同分，按笔记编号升序排列。可切换策略检查首条结果。
          </p>
        </div>
        <p v-else-if="selected.result.error">
          {{ selected.result.error }} <span>查看 JSON 了解详情。</span>
        </p>
        <div v-else>
          <h3>{{ selected.result.id }} · {{ selected.result.title }}</h3>
          <p>{{ selected.result.text }}</p>
        </div>
      </template>
      <p v-else-if="selected.kind === 'answer'">
        本轮未请求新工具，循环结束。{{ selected.sources.length ? '已读取 ' + selected.sources.join('、') : '' }}
      </p>
      <p v-else-if="selected.kind === 'retry'">
        第 {{ selected.attempt }} 次重试（{{ selected.reason }}），等待 {{ selected.delay }} 秒后重发本轮请求，不消耗轮次上限。
      </p>
      <p v-else-if="selected.kind === 'guard'">
        检测到未读取的引用编号 {{ selected.invalid.join('、') }}。当前已读笔记：{{
          selected.read.length ? selected.read.join('、') : '无'
        }}。已要求模型删除越界引用后重答。
      </p>
      <p v-else>停止原因 · {{ selected.reason }}</p>
    </div>
    <div class="card answer" v-if="last?.kind === 'answer'" aria-live="polite">
      <div class="panelTitle">
        <h2><MessageSquareText />最终回答</h2>
        <span class="mini">{{ config.mode === 'demo' ? '原文摘录' : '模型生成' }}</span>
        <div class="spacer"></div>
        <button
          v-if="last.sources.length"
          class="link"
          @click="
            select(
              steps.findIndex((s) => s.kind === 'tool' && s.name === 'read_note' && !!s.result.id),
            )
          "
        >
          查看原文<ArrowRight />
        </button>
      </div>
      <p>{{ last.text }}</p>
    </div>
    <div class="notice" v-else-if="error || last?.kind === 'stop'" role="alert">
      {{ error || (last?.kind === 'stop' ? last.text : '') }}
    </div>
  </section>
</template>

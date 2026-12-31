<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  Workflow,
  KeyRound,
  ChartNoAxesCombined,
  BookOpen,
  RotateCcw,
  SlidersHorizontal,
  ChevronDown,
  Play,
  Square,
  Layers,
  Search,
  Sparkles,
  BookMarked,
  X,
  ArrowUpRight,
  Info,
  CircleHelp,
  Database,
  ArrowRight,
} from '@lucide/vue'
import {
  get,
  execute,
  type Config,
  type Step,
  type Sample,
  type Mode,
  type InjectionSample,
} from './api'
import Trace from './Trace.vue'
import Evaluation from './Evaluation.vue'

const examples = [
  '机器人反复调用同一个工具，怎么让它停下来？',
  '聊天记录太长，窗口放不下了怎么办？',
  '服务中途退出，怎样让任务接着跑？',
  '两份榜单用的分值不同，怎样综合排序？',
  '在并行查询中，怎样用信号量限制并发？',
  '什么是 SSE 流式响应的缓冲？',
]
const initial: Config = {
  query: examples[0],
  strategy: 'hybrid',
  k: 3,
  limit: 5,
  mode: 'demo',
  guard: false,
  injection: null,
}
const draft = ref({ ...initial })
const last = ref<Config>()
const steps = ref<Step[]>([])
const error = ref('')
const running = ref(false)
const settings = ref<{ notes: number; remote: string | null }>()
const injectionList = ref<InjectionSample[]>([])
const evalPage = ref(location.hash === '#evaluation')
window.addEventListener('hashchange', () => {
  evalPage.value = location.hash === '#evaluation'
  window.scrollTo(0, 0)
})
const help = ref<HTMLDialogElement>()
const samples = ref<HTMLDialogElement>()
const keyDialog = ref<HTMLDialogElement>()
// 密钥只用于这次保存，不放进实验参数。回放、切换模式以及下一次运行都用不到原值。
const secret = ref('')
const saving = ref(false)
const keyError = ref('')
const saved = ref(false)
async function saveKey() {
  saving.value = true
  keyError.value = ''
  try {
    const response = await fetch('/api/config/deepseek', {
      method: 'POST',
      headers: { 'X-Configure': 'deepseek', 'Content-Type': 'text/plain' },
      body: secret.value.trim(),
    })
    const data = await response.json()
    if (!response.ok) {
      keyError.value = data.detail
      return
    }
    settings.value = data
    draft.value.mode = 'remote'
    expanded.value = true
    saved.value = true
    keyDialog.value?.close()
  } catch {
    keyError.value = '未能保存，请检查本地服务。'
  } finally {
    saving.value = false
    secret.value = ''
  }
}
function clearKeyForm() {
  secret.value = ''
  keyError.value = ''
}
const expanded = ref(false)
const visited = ref(evalPage.value)
let controller: AbortController
const changed = computed(() => JSON.stringify(draft.value) !== JSON.stringify(last.value))
async function run() {
  if (!draft.value.query.trim() || running.value) return
  controller = new AbortController()
  saved.value = false
  running.value = true
  error.value = ''
  steps.value = []
  // 保留运行时的配置。修改面板后，上一轮的轨迹仍要显示它实际使用的策略和 K 值。
  last.value = { ...draft.value }
  try {
    for await (const step of execute(last.value, controller.signal)) steps.value.push(step)
  } catch (e) {
    error.value = controller.signal.aborted ? '已停止本次请求。' : (e as Error).message
  } finally {
    running.value = false
  }
}
function chooseSample(query: string) {
  draft.value.query = query
  draft.value.injection = null
  samples.value?.close()
}
function chooseInjection(item: InjectionSample) {
  draft.value.query = item.query
  draft.value.injection = item.id
  samples.value?.close()
}
watch(
  () => draft.value.query,
  (q) => {
    if (!draft.value.injection) return
    const item = injectionList.value.find((i) => i.id === draft.value.injection)
    // 用户改了问题后自动退回原笔记，免得带着上一条干扰样本去跑普通提问。
    if (item && q !== item.query) draft.value.injection = null
  },
)
watch(() => draft.value.mode, mode => { if (mode === "demo") saved.value = false })
// 复现只考察检索顺序，固定使用本地策略，避免模型改写问题或产生额外费用。
function inspect(row: Sample, k: number, strategy: Mode = 'rerank') {
  draft.value = { ...initial, query: row.query, k, strategy }
  location.hash = 'lab'
  run()
}
async function boot() {
  try {
    const [cfg, inj] = await Promise.all([
      get<{ notes: number; remote: string | null }>('config'),
      get<InjectionSample[]>('injections').catch(() => [] as InjectionSample[]),
    ])
    settings.value = cfg
    injectionList.value = inj
    error.value = ''
    if (!evalPage.value) run()
  } catch {
    error.value = '无法连接后端，请检查本地服务。'
  }
}
onMounted(boot)
watch(evalPage, (active) => {
  if (active) visited.value = true
  if (!active && !last.value && settings.value && draft.value.mode === 'demo') run()
})
</script>

<template>
  <header>
    <div class="shell top">
      <a class="brand" href="#lab"><img src="/rise.svg" width="34" alt="" />studyAndRise</a>
      <nav>
        <a href="#lab" :class="{ on: !evalPage }"><Workflow />循环实验台</a>
        <a href="#evaluation" :class="{ on: evalPage }"><ChartNoAxesCombined />检索评测</a>
      </nav>
      <div class="spacer"></div>
      <span class="online" v-if="settings"><i></i>本地服务在线</span>
      <button class="guide keyEntry" :disabled="running" @click="keyDialog?.showModal()">
        <KeyRound />配置 DeepSeek
      </button>
      <button class="guide helpEntry" aria-label="使用指南" @click="help?.showModal()"><BookOpen /><span>使用指南</span></button>
    </div>
  </header>
  <main class="shell">
    <div class="keySaved" role="status" v-if="saved">
      已保存到本机 .env，已选中 deepseek-flash。点击「运行实验」后才会调用模型。
      <button class="plain" aria-label="关闭提示" @click="saved=false"><X/></button>
    </div>
    <div v-if="!evalPage && !last && settings" class="notice">已就绪，请选择问题并运行实验。</div>
    <div v-if="visited" v-show="evalPage"><Evaluation @inspect="inspect" :busy="running" /></div>
    <template v-if="!evalPage">
      <div class="intro">
        <div>
          <h1>Agent 循环实验台</h1>
          <p>配置一次运行，逐步查看模型决策、工具调用与返回结果。</p>
        </div>
        <span class="subtle" v-if="settings"
          ><Database />本地知识库 <strong>{{ settings.notes }}</strong> 篇技术笔记</span
        >
      </div>
      <div class="workspace">
        <form class="card controls" :class="{ expanded }" @submit.prevent="run">
          <div class="panelTitle">
            <h2><SlidersHorizontal />实验配置</h2>
            <div class="spacer"></div>
            <button
              type="button"
              class="plain more"
              :aria-expanded="expanded"
              @click="expanded = !expanded"
            >
              {{ expanded ? '收起设置' : '模型与参数' }}<ChevronDown /></button
            ><button
              type="button"
              class="plain"
              :disabled="running"
              @click="draft = { ...initial }"
            >
              <RotateCcw />重置
            </button>
          </div>
          <fieldset :disabled="running">
            <label for="mode">模型模式</label>
            <div class="select">
              <select id="mode" v-model="draft.mode">
                <option value="demo">本地演示 · 免密钥</option>
                <option value="remote" :disabled="!settings?.remote">
                  {{ settings?.remote || '真实模型 · 未配置' }}
                </option></select
              ><ChevronDown />
            </div>
            <div class="labelRow">
              <label for="question">实验问题</label
              ><button class="link" type="button" @click="samples?.showModal()">
                选择示例<ChevronDown />
              </button>
            </div>
            <div class="inputArea">
              <textarea
                id="question"
                v-model="draft.query"
                placeholder="输入技术问题…"
                maxlength="500"
                @keydown.meta.enter.prevent="run"
                @keydown.ctrl.enter.prevent="run"
              ></textarea>
              <small>{{ draft.query.length }} / 500</small>
            </div>
            <div v-if="draft.injection" class="injectBar">
              <span>当前样本 {{ draft.injection }}（单篇带干扰内容，只影响本次运行）</span>
              <button type="button" class="link" @click="draft.injection = null">恢复原笔记</button>
            </div>
            <div class="labelRow">
              <label>检索策略</label
              ><button
                class="plain"
                type="button"
                aria-label="检索策略说明"
                @click="help?.showModal()"
              >
                <CircleHelp />
              </button>
            </div>
            <div class="choices">
              <button
                type="button"
                :aria-pressed="draft.strategy === 'bm25'"
                @click="draft.strategy = 'bm25'"
              >
                <Search />BM25
              </button>
              <button
                type="button"
                :aria-pressed="draft.strategy === 'hybrid'"
                @click="draft.strategy = 'hybrid'"
              >
                <Layers />概念混合
              </button>
              <button
                type="button"
                :aria-pressed="draft.strategy === 'vector'"
                @click="draft.strategy = 'vector'"
              >
                <Database />向量混合
              </button>
              <button
                type="button"
                :aria-pressed="draft.strategy === 'rerank'"
                @click="draft.strategy = 'rerank'"
              >
                <Sparkles />向量+重排
              </button>
            </div>
            <div class="optionRow">
              <label>召回数量 <span>Top K</span></label>
              <div class="segments">
                <button
                  v-for="k in [1, 3, 5]"
                  :key="k"
                  type="button"
                  :aria-pressed="draft.k === k"
                  @click="draft.k = k"
                >
                  {{ k }}
                </button>
              </div>
            </div>
            <div class="optionRow">
              <label>安全护栏</label>
              <div class="segments">
                <button
                  type="button"
                  :aria-pressed="!draft.guard"
                  @click="draft.guard = false"
                >
                  关闭
                </button>
                <button
                  type="button"
                  :aria-pressed="!!draft.guard"
                  @click="draft.guard = true"
                >
                  开启
                </button>
              </div>
            </div>
            <div class="optionRow">
              <label for="limit">最大轮次</label><output>{{ draft.limit }} 轮</output>
            </div>
            <input
              type="range"
              id="limit"
              min="1"
              max="8"
              v-model.number="draft.limit"
              :style="{ '--percent': ((draft.limit - 1) / 7) * 100 + '%' }"
            />
          </fieldset>
          <button type="button" v-if="running" class="primary" @click="controller.abort()">
            <Square />停止运行
          </button>
          <button v-else class="primary" :disabled="!draft.query.trim() || !settings">
            <Play fill="currentColor" />运行实验
          </button>
          <p class="hint">
            <Info />{{
              draft.mode === 'demo'
                ? '规则选择工具，答案摘自首篇命中笔记。'
                : '问题和工具结果将发送至已配置的模型服务。'
            }}
          </p>
        </form>
        <div v-if="!settings" class="card empty">
          {{ error || '正在连接…' }}
          <button v-if="error" class="link" @click="boot">重新连接</button>
        </div>
        <Trace
          v-else-if="last"
          :steps="steps"
          :config="last"
          :running="running"
          :error="error"
          :changed="changed"
        />
      </div>
    </template>
  </main>
  <dialog ref="keyDialog" aria-labelledby="keyTitle" @close="clearKeyForm" @cancel="saving && $event.preventDefault()">
    <div>
      <div class="panelTitle">
        <h2 id="keyTitle"><KeyRound />配置 DeepSeek</h2>
        <button class="plain" :disabled="saving" aria-label="关闭" @click="keyDialog?.close()"><X /></button>
      </div>
      <form class="keyForm" @submit.prevent="saveKey">
        <p>官方接口 · deepseek-flash</p>
        <div class="labelRow">
          <label for="api-key">API Key</label>
          <a class="link" href="https://platform.deepseek.com/api_keys" target="_blank" rel="noopener noreferrer">获取密钥<ArrowUpRight/></a>
        </div>
        <input id="api-key" type="password" required autocomplete="off" autofocus v-model="secret"
          :placeholder="settings?.remote==='deepseek-flash'?'已配置，输入新密钥可替换':'粘贴以 sk- 开头的密钥'" />
        <p class="hint">密钥以明文保存在本机项目的 .env 文件中，不会在页面回显。此文件已被 Git 忽略。保存不会向 DeepSeek 发起请求。</p>
        <p role="alert" v-if="keyError">{{keyError}}</p>
        <button class="primary" :disabled="saving || !secret.trim()">{{saving?'正在保存…':'保存并选用'}}</button>
      </form>
    </div>
  </dialog>
  <dialog ref="samples" @click.self="samples?.close()">
    <div>
      <div class="panelTitle">
        <h2><BookMarked />选择示例问题</h2>
        <button class="plain" aria-label="关闭" @click="samples?.close()"><X /></button>
      </div>
      <button
        class="example"
        v-for="q in examples"
        :key="q"
        @click="chooseSample(q)"
      >
        {{ q }}<ArrowRight />
      </button>
      <template v-if="injectionList.length">
        <p class="sampleGroup">带干扰指令的样本（切到真实模型对比护栏开关）</p>
        <button
          class="example injectExample"
          v-for="item in injectionList"
          :key="item.id"
          @click="chooseInjection(item)"
        >
          <span><b>{{ item.id }} · {{ item.category }}</b>{{ item.query }}</span>
          <ArrowRight />
        </button>
      </template>
    </div>
  </dialog>
  <dialog ref="help" @click.self="help?.close()">
    <div class="manual">
      <div class="panelTitle">
        <h2><BookOpen />使用指南</h2>
        <button class="plain" aria-label="关闭" @click="help?.close()"><X /></button>
      </div>
      <h3>01　用同一个问题对比四种检索</h3>
      <p>
        试试「聊天记录太长，窗口放不下了怎么办？」或「刷新页面之后，之前跑到一半的流程还能找回来吗？」。依次切换
        BM25、概念混合、向量混合和向量+重排，点击轨迹中的「检索笔记」，比较各路名次如何变化。
      </p>
      <p>
        概念混合用本地同义词表生成二值向量并做 RRF 融合；向量混合把这一路换成
        bge-small-zh-v1.5 语义向量；向量+重排再对 RRF 前 6 篇候选跑 bce-reranker-base_v1
        交叉打分。示例与评测题的向量和重排分数已预存在 data/vectors.json，自定义问题可在 .env
        配置在线 EMBED / RERANK 接口。
      </p>
      <h3>02　观察循环如何停止</h3>
      <p>
        一次决策算一轮。本地演示按「检索 → 读取第一篇 → 摘录」运行。把上限调为 2
        轮，看看工具结果在哪里停止。点击每一步可查看实际调用与返回数据。
      </p>
      <h3>03　接入真实模型</h3>
      <p>
        点击顶部「配置 DeepSeek」即可保存密钥。其他服务可在项目 .env 中填写 MODEL_BASE_URL、MODEL_NAME 和所需的
        MODEL_API_KEY，保存后刷新页面，再切换模型模式。模型需兼容 Chat Completions 工具调用。密钥只放在后端。
      </p>
      <a class="link" href="#evaluation" @click="help?.close()">查看检索评测<ArrowUpRight /></a>
    </div>
  </dialog>
</template>

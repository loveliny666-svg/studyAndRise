<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { ArrowUpRight, RotateCw, ChartNoAxesCombined, Info, Rows3 } from '@lucide/vue'
import { get, type Mode, type Report, type Sample } from './api'
defineProps<{ busy: boolean }>()
defineEmits<{ inspect: [row: Sample, k: number, strategy: Mode] }>()
const k = ref(3),
  dataset = ref<'cases' | 'holdout'>('cases'),
  focus = ref<'hybrid' | 'vector' | 'rerank'>('rerank'),
  filter = ref('全部'),
  report = ref<Report>(),
  loading = ref(false),
  error = ref('')
const variants = ['bm25', 'hybrid', 'vector', 'rerank'] as const
const names: Record<Mode, string> = {
  bm25: 'BM25 关键词',
  hybrid: '概念混合',
  vector: '向量混合',
  rerank: '向量+重排',
}
function change(row: Sample) {
  // 名次越小越好。把未命中放到所有有效名次之后，两路都没命中时归入持平。
  const delta = (row.bm25 ?? Infinity) - (row[focus.value] ?? Infinity)
  return delta > 0 ? '提升' : delta < 0 ? '下降' : '持平'
}
const rows = computed(() =>
  report.value?.rows.filter((r) => filter.value === '全部' || change(r) === filter.value),
)
async function refresh() {
  loading.value = true
  error.value = ''
  try {
    report.value = await get('evaluation/' + k.value + '?cases=' + dataset.value)
  } catch {
    error.value = '评测服务不可用，请重新运行。'
  } finally {
    loading.value = false
  }
}
watch([k, dataset], refresh, { immediate: true })
</script>

<template>
  <div class="intro">
    <div>
      <h1>检索评测</h1>
      <p>在同一份标注集上比较四路排序方式，点击「复现」查看工具调用。</p>
    </div>
    <div class="evalTools">
      <div class="segments">
        <button
          :disabled="loading"
          :aria-pressed="dataset === 'cases'"
          @click="dataset = 'cases'"
        >
          开发集 24
        </button>
        <button
          :disabled="loading"
          :aria-pressed="dataset === 'holdout'"
          @click="dataset = 'holdout'"
        >
          留出集 12
        </button>
      </div>
      Top K
      <div class="segments">
        <button
          v-for="n in [1, 3, 5]"
          :key="n"
          :disabled="loading"
          :aria-pressed="k === n"
          @click="k = n"
        >
          {{ n }}
        </button>
      </div>
      <button class="primary" :disabled="loading" @click="refresh">
        <RotateCw :class="{ spin: loading }" />重新评测
      </button>
    </div>
  </div>
  <div v-if="error" class="notice">{{ error }}</div>
  <template v-else-if="report">
    <div class="charts">
      <div class="card metric" v-for="measure in ['recall', 'mrr'] as const" :key="measure">
        <h2><ChartNoAxesCombined />{{ measure === 'recall' ? 'Recall' : 'MRR' }}@{{ report.k }}</h2>
        <p>
          {{
            measure === 'recall'
              ? '前 K 篇中找到目标笔记的问题占比'
              : '首篇正确笔记的排名倒数均值，未命中按 0 分'
          }}
        </p>
        <div class="bar" v-for="mode in variants" :key="mode">
          <label>{{ names[mode] }}</label>
          <div>
            <div :class="mode" :style="{ width: report.metrics[mode][measure] * 100 + '%' }"></div>
          </div>
          <b>{{
            measure === 'recall'
              ? (report.metrics[mode].recall * 100).toFixed(1) + '%'
              : report.metrics[mode].mrr.toFixed(3)
          }}</b>
        </div>
      </div>
    </div>
    <p class="caption">
      <Info />{{ report.rows.length }} 道{{ dataset === 'cases' ? '开发集' : '留出集' }}题目，每道标注
      1 篇目标笔记。向量与重排使用预存离线快照，只评检索排名，不代表模型回答质量。
    </p>
    <div class="card list">
      <div class="panelTitle">
        <h2><Rows3 />逐题对照</h2>
        <div class="segments">
          <button
            v-for="m in ['hybrid', 'vector', 'rerank'] as const"
            :key="m"
            :aria-pressed="focus === m"
            @click="focus = m"
          >
            比 {{ names[m] }}
          </button>
        </div>
        <div class="segments">
          <button
            v-for="item in ['全部', '提升', '下降', '持平']"
            :key="item"
            :aria-pressed="filter === item"
            @click="filter = item"
          >
            {{ item }} {{ report.rows.filter((r) => item === '全部' || change(r) === item).length }}
          </button>
        </div>
      </div>
      <div class="tableWrap">
        <table>
          <thead>
            <tr>
              <th>问题 / 目标笔记</th>
              <th>BM25</th>
              <th>概念混合</th>
              <th>向量混合</th>
              <th>向量+重排</th>
              <th>较 BM25</th>
              <th>本地演示</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in rows" :key="row.query">
              <td>
                {{ row.query }}<small>{{ row.group }} · {{ row.target }}　{{ row.title }}</small>
              </td>
              <td data-for="BM25">{{ row.bm25 ? '#' + row.bm25 : '未命中' }}</td>
              <td data-for="概念混合">{{ row.hybrid ? '#' + row.hybrid : '未命中' }}</td>
              <td data-for="向量混合">{{ row.vector ? '#' + row.vector : '未命中' }}</td>
              <td data-for="向量+重排">{{ row.rerank ? '#' + row.rerank : '未命中' }}</td>
              <td>
                <span
                  class="badge"
                  :class="{ green: change(row) === '提升', amber: change(row) === '下降' }"
                  >{{ change(row) }}</span
                >
              </td>
              <td>
                <button
                  class="link"
                  :disabled="busy"
                  @click="$emit('inspect', row, report.k, focus)"
                >
                  复现<ArrowUpRight />
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="!rows?.length" class="empty">此配置下没有对应的样本。</p>
    </div>
  </template>
</template>

package main

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// Граф — матрица смежности в битовых масках (до 62 вершин)

type Graph struct {
	N   int
	adj []uint64
}

// newGraph генерирует случайный граф G(N, p).
func newGraph(N int, p float64, rng *rand.Rand) *Graph {
	g := &Graph{N: N, adj: make([]uint64, N)}
	for i := 0; i < N; i++ {
		for j := i + 1; j < N; j++ {
			if rng.Float64() < p {
				g.adj[i] |= 1 << uint(j)
				g.adj[j] |= 1 << uint(i)
			}
		}
	}
	return g
}

// Поиск клик и независимых множеств (битовая оптимизация + трюк Госпера)

// isClique: для каждой вершины v ⊂ subset проверяет, что все вершины subset
// с бо́льшим индексом — соседи v (каждая пара проверяется ровно раз)
func isClique(adj []uint64, subset uint64) bool {
	tmp := subset
	for tmp != 0 {
		lsb := tmp & -tmp
		v := bits.TrailingZeros64(lsb)
		higher := subset &^ ((lsb << 1) - 1) // вершины subset с индексом > v
		if adj[v]&higher != higher {
			return false
		}
		tmp ^= lsb
	}
	return true
}

// isIndepSet: аналогично — проверяем отсутствие рёбер
func isIndepSet(adj []uint64, subset uint64) bool {
	tmp := subset
	for tmp != 0 {
		lsb := tmp & -tmp
		v := bits.TrailingZeros64(lsb)
		higher := subset &^ ((lsb << 1) - 1)
		if adj[v]&higher != 0 {
			return false
		}
		tmp ^= lsb
	}
	return true
}

// gosper: следующее k-подмножество в лексикографическом порядке (трюк Госпера)
func gosper(x uint64) uint64 {
	c := x & -x
	r := x + c
	return (((r ^ x) >> 2) / c) | r
}

// hasClique: есть ли в графе клика размера k?
func hasClique(g *Graph, k int) bool {
	if k > g.N || k > 62 || k <= 0 {
		return false
	}
	start := uint64(1)<<uint(k) - 1
	limit := uint64(1) << uint(g.N)
	for x := start; x < limit; x = gosper(x) {
		if isClique(g.adj, x) {
			return true
		}
	}
	return false
}

// hasIndepSet: есть ли независимое множество (антиклика) размера k?
func hasIndepSet(g *Graph, k int) bool {
	if k > g.N || k > 62 || k <= 0 {
		return false
	}
	start := uint64(1)<<uint(k) - 1
	limit := uint64(1) << uint(g.N)
	for x := start; x < limit; x = gosper(x) {
		if isIndepSet(g.adj, x) {
			return true
		}
	}
	return false
}

func hasCliqueOrIndepSet(g *Graph, n, m int) bool {
	return hasClique(g, n) || hasIndepSet(g, m)
}

// Параллельные утилиты (горутины по числу ядер процессора)

// estimateProb: параллельная оценка P(∃ клика n или антиклика m в G(N,p)).
func estimateProb(N int, p float64, n, m, numTrials int) float64 {
	numCPU := runtime.NumCPU()
	perWorker := (numTrials + numCPU - 1) / numCPU
	var hits int64
	var wg sync.WaitGroup

	for w := 0; w < numCPU; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rng := rand.New(rand.NewSource(rand.Int63()))
			var local int64
			for i := 0; i < perWorker; i++ {
				if hasCliqueOrIndepSet(newGraph(N, p, rng), n, m) {
					local++
				}
			}
			atomic.AddInt64(&hits, local)
		}()
	}
	wg.Wait()
	return float64(hits) / float64(numCPU*perWorker)
}

// findCounterexample: ищет граф G(N,p) без клики n и без антиклики m
// При первой находке все горутины прекращают работу — ранний выход
func findCounterexample(N int, p float64, n, m, numTrials int) bool {
	numCPU := runtime.NumCPU()
	perWorker := (numTrials + numCPU - 1) / numCPU
	var found int64
	var wg sync.WaitGroup

	for w := 0; w < numCPU; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rng := rand.New(rand.NewSource(rand.Int63()))
			for i := 0; i < perWorker; i++ {
				if atomic.LoadInt64(&found) != 0 {
					return // уже нашли — выходим
				}
				if !hasCliqueOrIndepSet(newGraph(N, p, rng), n, m) {
					atomic.StoreInt64(&found, 1)
					return
				}
			}
		}()
	}
	wg.Wait()
	return found != 0
}


// Задание 1: диагональные числа Рамсея R(n,n), p = 1/2

func task1(nValues []int, numTrials, maxN int) {
	fmt.Println("================================================================")
	fmt.Println("ЗАДАНИЕ 1: Диагональные числа Рамсея  R(n, n)")
	fmt.Println("Граф: G(N, 1/2),  клика или антиклика размера n")
	fmt.Println("================================================================")

	for _, n := range nValues {
		Nstart := int(math.Floor(math.Pow(2, float64(n)/2)))
		if Nstart < n {
			Nstart = n
		}
		fmt.Printf("\n── n = %d  (старт с N = %d) ──\n", n, Nstart)
		fmt.Printf("%5s  %30s  %9s\n", "N", "P(есть клика или антиклика)", "время, с")
		fmt.Println("--------------------------------------------------")

		for N := Nstart; N <= maxN; N++ {
			t0 := time.Now()
			prob := estimateProb(N, 0.5, n, n, numTrials)
			elapsed := time.Since(t0).Seconds()
			fmt.Printf("%5d  %30.4f  %9.2f\n", N, prob, elapsed)
			if prob >= 1.0 {
				fmt.Printf("  → P = 1.0 при N = %d: контрпримеров не найдено. Стоп.\n", N)
				break
			}
		}
	}
}

// ═══════════════════════════════════════════════════════════════════════════
// Задание 2: внедиагональные числа Рамсея R(n, m), разные p
// ═══════════════════════════════════════════════════════════════════════════

// estimateLowerBound: наибольший N ≤ maxN, при котором существует контрпример.
// R(n,m) > возвращаемое значение.
func estimateLowerBound(n, m int, p float64, numTrials, maxN int) int {
	Nstart := int(math.Floor(math.Pow(2, float64(n)/2)))
	if Nstart < n {
		Nstart = n
	}
	lastCE := Nstart - 1
	for N := Nstart; N <= maxN; N++ {
		if findCounterexample(N, p, n, m, numTrials) {
			lastCE = N
		} else {
			break
		}
	}
	return lastCE
}

func task2(nValues, offsets []int, pValues []float64, numTrials, maxN int) {
	fmt.Println("\n================================================================")
	fmt.Println("ЗАДАНИЕ 2: Внедиагональные числа Рамсея  R(n, m)")
	fmt.Println("Клика размера n, антиклика размера m, разные p")
	fmt.Println("================================================================")

	for _, n := range nValues {
		for _, off := range offsets {
			m := n + off
			fmt.Printf("\n── R(%d, %d) ──\n", n, m)
			fmt.Printf("%5s  %24s\n", "p", "нижняя оценка  R(n,m) >")
			fmt.Println("---------------------------------")

			bestP := 0.0
			bestLB := -1

			for _, p := range pValues {
				lb := estimateLowerBound(n, m, p, numTrials, maxN)
				fmt.Printf("%5.1f  %d\n", p, lb)
				if lb > bestLB {
					bestLB = lb
					bestP = p
				}
			}

			theor := theoreticalBestP(n, m, 1000)
			fmt.Printf("\n  Лучшее p = %.1f  →  R(%d,%d) > %d\n", bestP, n, m, bestLB)
			fmt.Printf("  (Теоретически ожидается p ≈ %.3f)\n", theor)
		}
	}
}

// Задание 3*: теоретический оптимум p при m = k * n

// logBinom: логарифм биномиального коэффициента C(n, k)
func logBinom(n, k int) float64 {
	res := 0.0
	for i := 0; i < k; i++ {
		res += math.Log(float64(n-i)) - math.Log(float64(i+1))
	}
	return res
}

// expectedCount: S(p) = C(N,n)*p^C(n,2) + C(N,m)*(1-p)^C(m,2)
// Вычисляется через log-sum-exp для численной устойчивости при больших N
func expectedCount(N, n, m int, p float64) float64 {
	if p <= 0 || p >= 1 {
		return math.Inf(1)
	}
	cn2 := float64(n * (n - 1) / 2)
	cm2 := float64(m * (m - 1) / 2)
	l1 := logBinom(N, n) + cn2*math.Log(p)
	l2 := logBinom(N, m) + cm2*math.Log(1-p)
	mx := math.Max(l1, l2)
	return math.Exp(mx) * (math.Exp(l1-mx) + math.Exp(l2-mx))
}

// goldenSectionSearch: минимум f на [lo, hi] методом золотого сечения
func goldenSectionSearch(f func(float64) float64, lo, hi, tol float64) float64 {
	phi := (math.Sqrt(5) - 1) / 2
	a, b := lo, hi
	c := b - phi*(b-a)
	d := a + phi*(b-a)
	for math.Abs(b-a) > tol {
		if f(c) < f(d) {
			b = d
		} else {
			a = c
		}
		c = b - phi*(b-a)
		d = a + phi*(b-a)
	}
	return (a + b) / 2
}

// theoreticalBestP: численно находит p*, минимизирующее S(p)
func theoreticalBestP(n, m, N int) float64 {
	return goldenSectionSearch(
		func(p float64) float64 { return expectedCount(N, n, m, p) },
		1e-9, 1-1e-9, 1e-10,
	)
}

func task3(nValues []int, kValues []float64) {
	fmt.Println("\n================================================================")
	fmt.Println("ЗАДАНИЕ 3*: Теоретический оптимум p  при  m = k·n")
	fmt.Println("  S(p) = C(N,n)*p^C(n,2) + C(N,m)*(1-p)^C(m,2) → min")
	fmt.Println("================================================================")

	for _, n := range nValues {
		fmt.Printf("\n── n = %d ──\n", n)
		fmt.Printf("%6s  %5s  %12s  %13s  %14s\n",
			"k", "m", "p* (N=100)", "p* (N=1000)", "p* (N=10000)")
		fmt.Println("--------------------------------------------------------")
		for _, k := range kValues {
			m := int(math.Round(k * float64(n)))
			if m <= n {
				continue
			}
			p100 := theoreticalBestP(n, m, 100)
			p1000 := theoreticalBestP(n, m, 1000)
			p10000 := theoreticalBestP(n, m, 10000)
			fmt.Printf("%6.1f  %5d  %12.4f  %13.4f  %14.4f\n",
				k, m, p100, p1000, p10000)
		}
	}

	fmt.Println("\nПроверка k=1 (симметричный случай, ожидается p* = 0.5000):")
	for _, n := range []int{3, 4, 5} {
		p := theoreticalBestP(n, n, 10000)
		fmt.Printf("  n=m=%d: p* = %.4f\n", n, p)
	}
}


func main() {
	fmt.Printf("Процессор: %d логических ядер (горутин)\n\n", runtime.NumCPU())

	// ── Задание 1 ───────────────────────────────────────────────────────────
	// numTrials=200, maxN=50.
	// Для n=5,6 поиск по C(N,n) подмножествам растёт быстро — при необходимости
	// уменьшите maxN.
	task1([]int{3, 4, 5, 6}, 200, 50)

	// ── Задание 2 ───────────────────────────────────────────────────────────
	task2(
		[]int{3, 4},
		[]int{1, 2, 3},
		[]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
		100,
		35,
	)

	// ── Задание 3* ──────────────────────────────────────────────────────────
	task3(
		[]int{3, 4, 5},
		[]float64{1.0, 1.5, 2.0, 2.5, 3.0},
	)
}

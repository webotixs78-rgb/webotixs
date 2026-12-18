import {
  mockBlogPosts,
  mockPortfolio,
  mockServices,
  mockTestimonials,
  mockTeam,
  mockIndustries,
} from '@/lib/data/mock'

const defaultHomepage = {
  hero: {
    badge: 'Trusted by 200+ Global Clients',
    titlePrefix: 'We Build',
    titleHighlight: 'Digital',
    titleSuffix: 'Experiences',
    subtitle:
      'We build digital experiences that drive measurable business growth — combining bespoke web design, custom mobile engineering, and brand strategy. We partner with ambitious leaders to turn their vision into high-performance digital products and unforgettable user experiences.',
    primaryCtaText: 'Start Your Project',
    primaryCtaLink: '/contact',
    secondaryCtaText: 'View Our Work',
    secondaryCtaLink: '/portfolio',
  },
  stats: [
    { label: 'Successful Projects', value: '150+' },
    { label: 'Client Satisfaction', value: '98%' },
    { label: 'Years Experience', value: '10+' },
    { label: 'Impressions Generated', value: '25M+' },
  ],
  reasons: [
    { title: 'Full-Stack Expertise', desc: 'End-to-end development covering web, mobile, database design, and cloud architecture.' },
    { title: 'Lightning Fast Delivery', desc: 'Iterative sprint releases delivering functional prototypes within weeks, not months.' },
    { title: 'Enterprise Security', desc: 'Bank-grade encryption, SOC2 readiness, and strictly audited deployment pipelines.' },
    { title: 'Conversion-Focused UX', desc: 'Data-driven designs mapped directly to user behavior analytics and high conversion.' },
    { title: 'Scalable Cloud Native', desc: 'Built on Next.js 16, Supabase, and AWS/Vercel edge for infinite auto-scaling.' },
    { title: '24/7 Dedicated Support', desc: 'Direct Slack channel access to our senior engineers with guaranteed SLA turnaround.' },
  ],
}

const fallbackMap: Record<string, any> = {
  blogs: mockBlogPosts,
  portfolio: mockPortfolio,
  services: mockServices,
  testimonials: mockTestimonials,
  team: mockTeam,
  industries: mockIndustries,
  homepage: defaultHomepage,
}

const SERVER_CACHE_TTL_MS = 60_000

let lastCMSError: string | null = null

export function getLastCMSError(): string | null {
  return lastCMSError
}

export function invalidateServerCMSCache(section?: string) {
  const globalStore: any = globalThis as any
  if (!globalStore.__webotixs_cms_meta) return
  if (section) {
    delete globalStore.__webotixs_cms_meta[section]
  } else {
    globalStore.__webotixs_cms_meta = {}
  }
}

function safeSetLocalStorage(key: string, data: any) {
  try {
    localStorage.setItem(key, JSON.stringify(data))
  } catch (e) {
    // If quota exceeded, try cleaning legacy base64 strings and retry
    try {
      const cleanData = JSON.parse(JSON.stringify(data), (k, v) => {
        if (typeof v === 'string' && v.startsWith('data:image')) return ''
        return v
      })
      localStorage.setItem(key, JSON.stringify(cleanData))
    } catch {}
  }
}

export async function getCMSData<T = any>(
  section: string,
  options?: { fresh?: boolean }
): Promise<T> {
  if (typeof window !== 'undefined') {
    try {
      const qs = options?.fresh ? '?fresh=1' : ''
      const res = await fetch(`/api/cms/${section}${qs}`, { cache: 'no-store' })
      if (res.ok) {
        const json = await res.json()
        const isLive = json.source && json.source !== 'fallback'
        if (
          json.success &&
          isLive &&
          json.data &&
          (Array.isArray(json.data) ? json.data.length > 0 : Object.keys(json.data).length > 0)
        ) {
          safeSetLocalStorage(`webotixs_cms_${section}`, json.data)
          return json.data as T
        }
      }
    } catch {}

    try {
      const local = localStorage.getItem(`webotixs_cms_${section}`)
      if (local) {
        const parsed = JSON.parse(local)
        if (parsed && (Array.isArray(parsed) ? parsed.length > 0 : Object.keys(parsed).length > 0)) {
          return parsed as T
        }
      }
    } catch {}
  } else {
    // Server-side environment: query Supabase Cloud Storage bucket with short TTL cache to prevent egress exhaustion
    const globalStore: any = globalThis as any
    if (!globalStore.__webotixs_cms_meta) globalStore.__webotixs_cms_meta = {}
    const cached = globalStore.__webotixs_cms_meta[section]

    if (!options?.fresh && cached && Date.now() - cached.fetchedAt < SERVER_CACHE_TTL_MS) {
      return cached.data as T
    }

    try {
      const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL
      const supabaseKey = process.env.SUPABASE_SERVICE_ROLE_KEY || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY

      if (supabaseUrl && supabaseKey) {
        const { createClient } = await import('@supabase/supabase-js')
        const supabase = createClient(supabaseUrl, supabaseKey, {
          auth: { autoRefreshToken: false, persistSession: false },
        })

        const { data: fileData, error } = await supabase.storage
          .from('webotixs_cms_data')
          .download(`${section}.json`)

        if (fileData && !error) {
          const text = await fileData.text()
          const json = JSON.parse(text)
          if (json && (Array.isArray(json) ? json.length > 0 : Object.keys(json).length > 0)) {
            globalStore.__webotixs_cms_meta[section] = { data: json, fetchedAt: Date.now() }
            if (!globalStore.__webotixs_cms_store) globalStore.__webotixs_cms_store = {}
            globalStore.__webotixs_cms_store[section] = json
            return json as T
          }
        } else if (error) {
          console.error(`[CMS Server Read Error] (${section}):`, error.message || error)
          // Serve stale live cache if available rather than dropping to factory defaults
          if (cached?.data) {
            return cached.data as T
          }
        }
      }
    } catch (err) {
      console.error(`[CMS Server Exception] (${section}):`, err)
      if (cached?.data) {
        return cached.data as T
      }
    }
  }

  return (fallbackMap[section] || []) as T
}

export async function saveCMSItem(section: string, item: any): Promise<any> {
  lastCMSError = null

  try {
    const res = await fetch(`/api/cms/${section}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ item }),
    })
    const json = await res.json().catch(() => ({}))
    if (res.ok && json.success) {
      if (typeof window !== 'undefined') {
        safeSetLocalStorage(`webotixs_cms_${section}`, json.data)
        window.dispatchEvent(new Event('storage'))
      }
      return json.data
    }
    lastCMSError = json?.error || `Failed to save ${section} (HTTP ${res.status})`
  } catch (err: any) {
    lastCMSError = err?.message || `Network error saving ${section}`
  }

  return null
}

export async function saveCMSList(section: string, data: any): Promise<any> {
  lastCMSError = null

  try {
    const res = await fetch(`/api/cms/${section}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data }),
    })
    const json = await res.json().catch(() => ({}))
    if (res.ok && json.success) {
      if (typeof window !== 'undefined') {
        safeSetLocalStorage(`webotixs_cms_${section}`, json.data)
        window.dispatchEvent(new Event('storage'))
      }
      return json.data
    }
    lastCMSError = json?.error || `Failed to save ${section} (HTTP ${res.status})`
  } catch (err: any) {
    lastCMSError = err?.message || `Network error saving ${section}`
  }

  return null
}

export async function deleteCMSItem(section: string, id: string): Promise<any> {
  lastCMSError = null

  try {
    const res = await fetch(`/api/cms/${section}?id=${encodeURIComponent(id)}`, { method: 'DELETE' })
    const json = await res.json().catch(() => ({}))
    if (res.ok && json.success) {
      if (typeof window !== 'undefined') {
        safeSetLocalStorage(`webotixs_cms_${section}`, json.data)
        window.dispatchEvent(new Event('storage'))
      }
      return json.data
    }
    lastCMSError = json?.error || `Failed to delete from ${section} (HTTP ${res.status})`
  } catch (err: any) {
    lastCMSError = err?.message || `Network error deleting from ${section}`
  }

  return null
}

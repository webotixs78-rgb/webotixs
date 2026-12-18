import { NextResponse } from 'next/server'
import { revalidatePath } from 'next/cache'
import { createAdminClient } from '@/lib/supabase/admin'
import { invalidateServerCMSCache } from '@/lib/data/cms'
import {
  mockBlogPosts,
  mockPortfolio,
  mockServices,
  mockTestimonials,
  mockTeam,
  mockIndustries,
} from '@/lib/data/mock'

const API_CACHE_TTL_MS = 300_000

// Global server-side cache so changes persist immediately across all pages/devices
const globalStore: Record<string, any> = globalThis as any
if (!globalStore.__webotixs_cms_store) {
  globalStore.__webotixs_cms_store = {
    blogs: [...mockBlogPosts],
    portfolio: [...mockPortfolio],
    services: [...mockServices],
    testimonials: [...mockTestimonials],
    team: [...mockTeam],
    industries: [...mockIndustries],
    media: [],
    homepage: {
      hero: {
        badge: 'Trusted by 200+ Global Clients',
        titlePrefix: 'We Build',
        titleHighlight: 'Digital',
        titleSuffix: 'Experiences',
        subtitle:
          'Premium web design, mobile apps, and brand identities crafted for ambitious businesses. We turn your vision into stunning digital products.',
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
    },
  }
}

if (!globalStore.__webotixs_cms_live_meta) {
  globalStore.__webotixs_cms_live_meta = {} as Record<string, { fetchedAt: number; isLive: boolean }>
}

const store = globalStore.__webotixs_cms_store
const liveMeta: Record<string, { fetchedAt: number; isLive: boolean }> = globalStore.__webotixs_cms_live_meta

function isQuotaError(err: any): boolean {
  if (!err) return false
  const msg = String(err.message || err.error || '')
  return err.status === 402 || err.statusCode === '402' || msg.includes('exceed_cached_egress_quota')
}

function isNotFoundError(err: any): boolean {
  if (!err) return false
  const msg = String(err.message || err.error || '').toLowerCase()
  return err.status === 404 || err.statusCode === '404' || msg.includes('not found') || msg.includes('object not found')
}

function revalidateAllCMSPaths(section: string) {
  invalidateServerCMSCache(section)
  try {
    revalidatePath('/')
    revalidatePath('/blog')
    revalidatePath('/blog/[slug]', 'page')
    revalidatePath('/portfolio')
    revalidatePath('/portfolio/[slug]', 'page')
    revalidatePath('/services')
    revalidatePath('/services/[slug]', 'page')
    revalidatePath('/industries')
    revalidatePath('/team')
    revalidatePath('/admin/services')
    revalidatePath('/admin/blogs')
    revalidatePath('/admin/portfolio')
    revalidatePath('/admin/media')
  } catch {}
}

async function fetchSectionFromSupabase(section: string): Promise<{ data?: any; error?: any }> {
  try {
    const supabase = createAdminClient()
    const { data: fileData, error } = await supabase.storage
      .from('webotixs_cms_data')
      .download(`${section}.json`)

    if (error) {
      return { error }
    }
    if (!fileData) {
      return { error: { message: 'Empty response from Supabase Storage' } }
    }
    const text = await fileData.text()
    const json = JSON.parse(text)
    return { data: json }
  } catch (err) {
    return { error: err }
  }
}

export const dynamic = 'force-dynamic'
export const revalidate = 0

export async function GET(
  request: Request,
  { params }: { params: Promise<{ section: string }> }
) {
  const { section } = await params
  const { searchParams } = new URL(request.url)
  const fresh = searchParams.get('fresh') === '1'
  const meta = liveMeta[section]

  if (!fresh && meta?.isLive && Date.now() - meta.fetchedAt < API_CACHE_TTL_MS && store[section]) {
    return NextResponse.json({ success: true, data: store[section], source: 'supabase_cache' })
  }

  const { data: json, error } = await fetchSectionFromSupabase(section)

  if (!error && json && (Array.isArray(json) ? json.length > 0 : Object.keys(json).length > 0)) {
    store[section] = json
    liveMeta[section] = { fetchedAt: Date.now(), isLive: true }
    return NextResponse.json({ success: true, data: json, source: 'supabase_storage' })
  }

  // If Supabase failed temporarily after we already fetched live data, keep serving live cached data
  if (meta?.isLive && store[section]) {
    return NextResponse.json({
      success: true,
      data: store[section],
      source: 'memory_live',
      warning: error?.message || 'Supabase temporarily unavailable',
    })
  }

  const data = store[section] || []
  return NextResponse.json({
    success: true,
    data,
    source: 'fallback',
    quotaExceeded: isQuotaError(error),
    error: error?.message || undefined,
  })
}

export async function POST(
  request: Request,
  { params }: { params: Promise<{ section: string }> }
) {
  const { section } = await params
  let body: any
  try {
    body = await request.json()
  } catch {
    return NextResponse.json({ success: false, error: 'Invalid JSON' }, { status: 400 })
  }

  // Download latest existing section state from Supabase Storage first so cold-started
  // serverless instances never overwrite existing items/images, and abort on non-404 errors.
  const { data: existingJson, error: downloadError } = await fetchSectionFromSupabase(section)

  if (downloadError && !isNotFoundError(downloadError) && !liveMeta[section]?.isLive) {
    const quota = isQuotaError(downloadError)
    return NextResponse.json(
      {
        success: false,
        quotaExceeded: quota,
        error: quota
          ? 'Supabase storage egress quota exceeded (HTTP 402). Upgrade or remove spend caps in Supabase to publish changes.'
          : downloadError.message || 'Could not reach Supabase Storage before saving',
      },
      { status: quota ? 402 : 503 }
    )
  }

  if (!downloadError && existingJson && (Array.isArray(existingJson) ? existingJson.length > 0 : Object.keys(existingJson).length > 0)) {
    store[section] = existingJson
    liveMeta[section] = { fetchedAt: Date.now(), isLive: true }
  }

  // Compute next state without mutating store prematurely if upload fails
  let nextState: any
  if (body.data !== undefined) {
    nextState = body.data
  } else if (body.item) {
    const current = Array.isArray(store[section]) ? [...store[section]] : []
    const idx = current.findIndex((i: any) => i.id === body.item.id)
    if (idx >= 0) {
      current[idx] = { ...current[idx], ...body.item, updated_at: new Date().toISOString() }
    } else {
      current.unshift(body.item)
    }
    nextState = current
  } else {
    return NextResponse.json({ success: false, error: 'Missing item or data payload' }, { status: 400 })
  }

  // Save merged state to Supabase Storage bucket for permanent cloud persistence
  try {
    const supabase = createAdminClient()
    const buffer = Buffer.from(JSON.stringify(nextState, null, 2))
    const { error: uploadError } = await supabase.storage
      .from('webotixs_cms_data')
      .upload(`${section}.json`, buffer, {
        contentType: 'application/json',
        upsert: true,
      })

    if (uploadError) {
      console.error('[CMS Save Error]:', uploadError)
      const quota = isQuotaError(uploadError)
      return NextResponse.json(
        {
          success: false,
          quotaExceeded: quota,
          error: quota
            ? 'Supabase storage quota exceeded (HTTP 402). Upgrade or remove spend caps in Supabase to save.'
            : uploadError.message || 'Failed to save to Supabase Storage',
        },
        { status: quota ? 402 : 500 }
      )
    }
  } catch (e: any) {
    console.error('[CMS Save Exception]:', e)
    return NextResponse.json(
      { success: false, error: e?.message || 'Unexpected error saving to Supabase Storage' },
      { status: 500 }
    )
  }

  store[section] = nextState
  liveMeta[section] = { fetchedAt: Date.now(), isLive: true }
  revalidateAllCMSPaths(section)

  return NextResponse.json({ success: true, data: store[section] })
}

export async function DELETE(
  request: Request,
  { params }: { params: Promise<{ section: string }> }
) {
  const { section } = await params
  const { searchParams } = new URL(request.url)
  const id = searchParams.get('id')

  if (!id) {
    return NextResponse.json({ success: false, error: 'Invalid ID' }, { status: 400 })
  }

  // Fetch latest state first before deleting
  const { data: existingJson, error: downloadError } = await fetchSectionFromSupabase(section)

  if (downloadError && !isNotFoundError(downloadError) && !liveMeta[section]?.isLive) {
    const quota = isQuotaError(downloadError)
    return NextResponse.json(
      {
        success: false,
        quotaExceeded: quota,
        error: quota
          ? 'Supabase storage quota exceeded (HTTP 402). Upgrade or remove spend caps in Supabase to delete.'
          : downloadError.message || 'Could not reach Supabase Storage before deleting',
      },
      { status: quota ? 402 : 503 }
    )
  }

  if (!downloadError && existingJson && Array.isArray(existingJson)) {
    store[section] = existingJson
    liveMeta[section] = { fetchedAt: Date.now(), isLive: true }
  }

  if (!Array.isArray(store[section])) {
    return NextResponse.json({ success: false, error: 'Invalid section' }, { status: 400 })
  }

  const nextState = store[section].filter((item: any) => item.id !== id)

  // Update in Supabase Storage
  try {
    const supabase = createAdminClient()
    const buffer = Buffer.from(JSON.stringify(nextState, null, 2))
    const { error: uploadError } = await supabase.storage
      .from('webotixs_cms_data')
      .upload(`${section}.json`, buffer, {
        contentType: 'application/json',
        upsert: true,
      })

    if (uploadError) {
      const quota = isQuotaError(uploadError)
      return NextResponse.json(
        {
          success: false,
          quotaExceeded: quota,
          error: quota
            ? 'Supabase storage quota exceeded (HTTP 402).'
            : uploadError.message || 'Failed to update Supabase Storage',
        },
        { status: quota ? 402 : 500 }
      )
    }
  } catch (e: any) {
    return NextResponse.json(
      { success: false, error: e?.message || 'Unexpected error updating Supabase Storage' },
      { status: 500 }
    )
  }

  store[section] = nextState
  liveMeta[section] = { fetchedAt: Date.now(), isLive: true }
  revalidateAllCMSPaths(section)

  return NextResponse.json({ success: true, data: store[section] })
}

import { t, type Lang } from './i18n';

export interface MeetingLoadResult {
  meeting: Record<string, unknown> | null;
  loadError: string | null;
  redirectTo: string | null;
  backendUrl: string;
}

export async function loadMeetingForPage(
  id: string | undefined,
  lang: Lang
): Promise<MeetingLoadResult> {
  const ui = t(lang);
  const backendUrl = import.meta.env.PUBLIC_BACKEND_URL ?? 'http://127.0.0.1:8000';

  if (!id) {
    return { meeting: null, loadError: ui.meetingLoadErrorInvalid, redirectTo: null, backendUrl };
  }

  try {
    const res = await fetch(`${backendUrl}/api/meetings/${id}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      return {
        meeting: null,
        loadError: (err as { detail?: string }).detail ?? ui.meetingNotFound,
        redirectTo: null,
        backendUrl,
      };
    }
    const meeting = (await res.json()) as Record<string, unknown>;
    const recordLang = meeting.language === 'en' ? 'en' : 'fa';
    if (recordLang !== lang) {
      return {
        meeting: null,
        loadError: null,
        redirectTo: `/${recordLang}/meeting/${id}`,
        backendUrl,
      };
    }
    return { meeting, loadError: null, redirectTo: null, backendUrl };
  } catch {
    return { meeting: null, loadError: ui.meetingBackendDown, redirectTo: null, backendUrl };
  }
}

import { toAnalysisResult } from '../reportAdapter';
import type { AnalysisDetailResponse } from '@/lib/types/api';

const base: AnalysisDetailResponse = {
  id: 'abc',
  startup_name: 'Acme',
  website: 'https://acme.example',
  description: 'desc',
  pitch_deck_url: null,
  founder_linkedin_urls: [],
  venture_score: 80,
  market_score: 75,
  founder_score: 70,
  traction_score: 85,
  recommendations: ['do x'],
  confidence: 0.9,
  engine_version: '1.0',
  processing_time_ms: 120,
  full_report: {},
  created_at: '2025-01-01T00:00:00Z',
};

describe('toAnalysisResult', () => {
  it('maps basic fields without crashing on empty report', () => {
    const r = toAnalysisResult(base);
    expect(r.id).toBe('abc');
    expect(r.startupName).toBe('Acme');
    expect(r.ventureScore.overall).toBe(8);
    expect(r.confidence).toBe(0.9);
    expect(r.processingTimeMs).toBe(120);
    expect(r.engineVersion).toBe('1.0');
  });

  it('handles null optional fields', () => {
    const r = toAnalysisResult({ ...base, engine_version: null, processing_time_ms: null });
    expect(r.engineVersion).toBeNull();
    expect(r.processingTimeMs).toBeNull();
  });
});
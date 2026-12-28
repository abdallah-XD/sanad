/**
 * Custom hook for health status polling.
 */

import { useState, useEffect, useCallback } from 'react';
import { getHealth } from '../services/api';
import type { HealthStatus } from '../types';

export function useHealth(pollInterval = 30000) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchHealth = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setError(null);
    } catch (err) {
      setError('Backend unreachable');
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    const id = setInterval(fetchHealth, pollInterval);
    return () => clearInterval(id);
  }, [fetchHealth, pollInterval]);

  return { health, error, refetch: fetchHealth };
}

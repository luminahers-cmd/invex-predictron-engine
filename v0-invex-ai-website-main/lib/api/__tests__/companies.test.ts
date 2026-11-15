import { listCompanies } from '../companies';

describe('companies API', () => {
  it('is defined', () => {
    expect(typeof listCompanies).toBe('function');
  });
});
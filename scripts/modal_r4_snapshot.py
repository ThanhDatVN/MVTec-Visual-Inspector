"""Final read-only billing and zero-task receipts for the bounded R4 experiments."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

account = int(os.environ['MVI_MODAL_ACCOUNT'])
if account not in (1, 3):
    raise ValueError('R4 uses only workspaces 1 and 3')
descriptions = {1: ('mvi-component-preserving-mask', 'mvi-component-mask-audit'),
                3: ('mvi-vector-residual-normal-smoke',)}
apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
apps = [r for r in apps if r['description'] in descriptions[account]]
if any(int(r['tasks']) for r in apps):
    raise ValueError('R4 still has active tasks; no final resource receipt saved')
root = Path('reports/studies/modal') / ('component-preserving-mask' if account == 1 else 'vector-residual-smoke')
receipt = {'account': account, 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
           'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary()), 'apps': apps}
(root / 'final-billing-and-apps.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
print(json.dumps({'account': account, 'active_r4_tasks': 0, 'gross_metered_usd': str(receipt['billing']['metered_cost'])}))

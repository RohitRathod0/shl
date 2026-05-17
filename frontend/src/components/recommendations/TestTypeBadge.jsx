import { TEST_TYPE_META } from '../../constants/testTypes'

export function TestTypeBadge({ code }) {
  const meta = TEST_TYPE_META[code?.trim()] ?? { label: code, short: code, color: 'bg-gray-100 text-gray-700' }
  return (
    <span
      className={`${meta.color} text-xs font-medium px-2 py-0.5 rounded-full`}
      title={meta.label}
    >
      {meta.short}
    </span>
  )
}

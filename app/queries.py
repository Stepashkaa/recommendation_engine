from sqlalchemy import text

SQL_SEARCH = text("""
select
  us.id as search_id,
  us.user_id as user_id,
  us.date_from as date_from,
  us.date_to as date_to,
  us.persons_count as persons_count,
  us.budget_min as budget_min,
  us.budget_max as budget_max,
  us.destination_city_id as destination_city_id
from user_searches us
where us.id = :search_id
""")

SQL_LAST_VIEWS = text("""
select
  tv.viewed_at,
  t.id as tour_id,
  t.base_city_id as base_city_id
from tour_views tv
join tours t on t.id = tv.tour_id
where tv.user_id = :user_id
order by tv.viewed_at desc
limit :limit
""")

SQL_LAST_BOOKINGS = text("""
select
  b.created_at,
  td.id as tour_departure_id,
  t.base_city_id as base_city_id
from bookings b
join tour_departures td on td.id = b.tour_departure_id
join tours t on t.id = td.tour_id
where b.user_id = :user_id
order by b.created_at desc
limit :limit
""")

# ✅ Кандидаты + arrival_city_id (через flights -> arrivalAirport.city)
# ⚠️ агрегация нужна из-за m2m (иначе будут дубли td)
SQL_CANDIDATES = text("""
select
  td.id as tour_departure_id,
  td.start_date,
  td.end_date,
  td.capacity_total,
  td.capacity_reserved,
  td.price_override,

  t.id as tour_id,
  t.title,
  t.description,
  t.duration_days,
  t.base_price,
  t.base_city_id,

  min(ac.id) as arrival_city_id

from tour_departures td
join tours t on t.id = td.tour_id

left join flight_tour_departure ftd on ftd.tour_departure_id = td.id
left join flights f on f.id = ftd.flight_id
left join airports aa on aa.id = f.arrival_airport_id
left join cities ac on ac.id = aa.city_id

where t.status = 'PUBLISHED'
  and t.is_active = true
  and td.status = 'PLANNED'
  and td.start_date >= current_date
  and (td.capacity_total - td.capacity_reserved) > 0

group by
  td.id, td.start_date, td.end_date, td.capacity_total, td.capacity_reserved, td.price_override,
  t.id, t.title, t.description, t.duration_days, t.base_price, t.base_city_id

order by td.start_date asc
limit :limit
""")
